"""Physically qualified, state-only scripted insertion demonstrations on the local Panda simulator."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path[:0] = [str(PROJECT / 'execution_round4'), str(ROOT / '6758_Final_Project/src')]
from upright_sim import UprightEnv, ASSET
from policy_steering.insertion_policy import local_training_example

CRITERIA_PATH = PROJECT / 'execution_2026-11-08/upright_pilot_criteria.json'
OBS_KEYS = ('row_xy', 'goal_xy', 'incoming_center_xyz', 'incoming_bottom_z', 'table_z', 'eef_xyz', 'eef_rotmat')
DEFAULT = PROJECT / 'outputs/motor_demonstrations_20261129_01'
PHYSICS_DT = .00025


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    import constraint_steering.environment as previous
    paths = [Path(__file__), Path(__file__).with_name('run_local.ps1'),
             PROJECT / 'execution_round4/upright_sim.py', CRITERIA_PATH,
             ROOT / '6758_Final_Project/src/policy_steering/insertion_policy.py',
             ROOT / '6758_Final_Project/src/policy_steering/mahjong_assets.py',
             ASSET, *sorted((ASSET.parent / 'assets').glob('*'))]
    return dict(files={str(p.relative_to(ROOT)): digest(p) for p in paths if p.is_file()},
                previous_environment_sha256=digest(Path(previous.__file__)),
                versions={p: version(p) for p in ('numpy', 'scipy', 'mujoco', 'robosuite', 'h5py')})


def make_plan(study, count, pilot):
    if count < 5 and not pilot:
        raise ValueError('At least five families are required for separate training and validation.')
    rng = np.random.default_rng(20261129 if not pilot else 20261128)
    # Fractional pitches avoid exact reuse of known local demonstration/evaluation families.
    excluded = set()
    for path in (PROJECT / 'outputs').glob('**/*layouts.json'):
        for row in read(path).get('layouts', []):
            if 'pitch_mm' in row:
                excluded.add(float(row['pitch_mm']))
    previous = PROJECT / 'outputs/round4_transfer_pilot_01/registration.json'
    if previous.exists():
        excluded.update(r['pitch_mm'] for r in read(previous)['layouts'])
    fit = read(PROJECT / 'outputs/round3_insertion_01/motor/fit_and_validation.json')
    excluded.update(float(r['family_id'].split('pitch-')[1].removesuffix('mm'))
                    for r in fit['trajectory_evidence'])
    rows = []
    for i in range(count):
        pitch = round(130.0137 + 12 * (i + .5) / count + (.0003 if pilot else 0), 4)
        if pitch in excluded:
            raise ValueError('Layout overlaps a known previous pitch family')
        rows.append(dict(layout_id=f'family_{i:03d}', family_id=f'upright-pitch-{pitch:.4f}mm',
                         split='development' if pilot else ('validation' if i % 5 == 2 else 'train'),
                         pitch_mm=pitch, yaw_deg=float(rng.uniform(-3, 3)),
                         center_xy=[float(rng.uniform(-.005, .005)), float(.1 + rng.uniform(-.005, .005))],
                         seed=int(202611290 + i)))
    plan = dict(schema='local_scripted_motor_demonstrations_v1', created_utc=datetime.now(timezone.utc).isoformat(),
                scope='Conditional upright insertion after scripted grasp/lift; state observations, no images or human teleoperation.',
                teacher='Geometry-feedback centering/lowering, still hold, opening and retreat; physically executed.',
                control_hz=20, physics_hz=int(1/PHYSICS_DT), sides=['left', 'right'], layouts=rows,
                physics_change='0.25 ms physics timestep to resolve resting mesh contact jitter; same assets, contacts and success thresholds.',
                criteria=read(CRITERIA_PATH), provenance=provenance(),
                known_excluded_pitches_mm=sorted(excluded),
                upstream_split_compatibility='Separate local dataset. Cross-check against upstream Round 4-6 split manifests before merging or evaluating.',
                selection='Every registered attempt retained; only eligible, protected final stable placements enter demonstration exports.',
                action_convention='7D absolute world OSC: xyz metres, axis-angle radians, gripper [-1 open,+1 close]. Native 10D uses first two rotation matrix rows.',
                windows='Eight consecutive center/lower commands with closed gripper from accepted episodes; family split inherited.')
    study.mkdir(parents=True, exist_ok=False)
    save(study / 'protocol.json', plan)
    (study/'collector_source.py').write_bytes(Path(__file__).read_bytes())
    (study/'launcher_source.ps1').write_bytes(Path(__file__).with_name('run_local.ps1').read_bytes())
    return plan


def sample(env):
    result = env.sample()
    body = env.tiles[2].root_body
    result.update(speed_m_s=float(np.linalg.norm(env.sim.data.get_body_xvelp(body))),
                  angular_speed_rad_s=float(np.linalg.norm(env.sim.data.get_body_xvelr(body))))
    return result


def observation(env):
    return {**env.motor_state(), 'qpos': env.sim.data.qpos.copy(), 'qvel': env.sim.data.qvel.copy(),
            'tile_poses': env.tile_poses(), 'time': np.array(env.sim.data.time)}


def qualify(trace, prior, checks, criteria, actions, dt=PHYSICS_DT):
    n = len(actions)
    substeps = round(.05/dt)
    if len(trace['t']) != n * substeps + 1:
        raise ValueError('Incomplete physical trace')
    for key, value in trace.items():
        if len(value) != len(trace['t']) or not np.isfinite(value).all():
            raise ValueError(f'Invalid physical field {key}')
    np.testing.assert_allclose(np.diff(trace['t']), dt, atol=1e-10, rtol=0)
    stable_samples = round(criteria['stable_window_s']/dt)+1
    tail = slice(-stable_samples, None)
    if len(trace['t'][tail]) != stable_samples:
        raise ValueError('Missing one-second final stability window')
    peak_m = np.maximum(trace['neighbor_displacement_m'].max(axis=0), prior[0])
    peak_deg = np.maximum(trace['neighbor_rotation_deg'].max(axis=0), prior[1])
    release_tick = int(np.flatnonzero(actions[:, -1] < 0)[0])
    # Contact may transition to table support while seating, but the object cannot be dropped earlier.
    carried = np.all(trace['pad_contacts'][:release_tick * substeps + 1], axis=1) | trace['table_target'][:release_tick * substeps + 1]
    gates = dict(eligible=all(checks.values()), controlled_until_release=bool(carried.all()),
                 neighbors_preserved=bool(np.all(peak_m <= criteria['neighbor_displacement_limit_m']) and
                                          np.all(peak_deg <= criteria['neighbor_rotation_limit_deg'])),
                 centered=bool(np.all(np.linalg.norm(trace['centering_error_m'][tail], axis=1) <= criteria['center_tolerance_m'])),
                 fits_gap=bool(np.all(trace['gap_clearances_m'][tail] >= 0)),
                 upright=bool(np.all(trace['tilt_deg'][tail] <= criteria['upright_tolerance_deg'])),
                 aligned=bool(np.all(trace['heading_error_deg'][tail] <= criteria['heading_tolerance_deg'])),
                 quiet=bool(np.all(trace['speed_m_s'][tail] <= criteria['max_speed_m_s']) and
                            np.all(trace['angular_speed_rad_s'][tail] <= criteria['max_angular_speed_rad_s'])),
                 table_supported=bool(np.all(trace['table_target'][tail])),
                 released=not bool(np.any(trace['robot_target'][tail])),
                 unpropped=not bool(np.any(trace['target_neighbor'][tail])))
    return dict(accepted=all(gates.values()), gates=gates, peak_neighbor_displacement_m=peak_m.tolist(),
                peak_neighbor_rotation_deg=peak_deg.tolist(),
                final_center_error_m=float(np.linalg.norm(trace['centering_error_m'][-1])),
                tail_max_center_error_m=float(np.linalg.norm(trace['centering_error_m'][tail], axis=1).max()),
                control_steps=n, physics_samples=len(trace['t']))


def collect_one(row, side, directory, criteria):
    start = time.monotonic()
    np.random.seed(row['seed'])
    env = UprightEnv(row['pitch_mm'], row['yaw_deg'], row['center_xy'], side)
    try:
        env.sim.model.opt.timestep = PHYSICS_DT
        env.model_timestep = PHYSICS_DT
        checks = env.prepare_grasp()
        receipt = dict(**row, side=side, checks=checks, accepted=False)
        if not all(checks.values()):
            receipt.update(reason='ineligible_prepared_start', wall_seconds=time.monotonic()-start)
            save(directory / 'qualification.json', receipt)
            return receipt
        initial = env.snapshot()
        prior = env.prior.copy()
        frames = [sample(env)]
        obs = [observation(env)]
        actions, stages = [], []
        env.observe_step = lambda: frames.append(sample(env))

        def step(command, stage):
            actions.append(np.asarray(command).copy())
            stages.append(stage)
            env.step(command)
            obs.append(observation(env))

        def move(target, ticks, stage, grip=1, dwell=0):
            origin = env.eef_position()
            rot = env.eef_rotation().as_rotvec()
            for f in np.r_[np.arange(1, ticks+1)/ticks, np.ones(dwell)]:
                w = f*f*(3-2*f)
                step(np.r_[origin+w*(target-origin), rot, grip], stage)

        # Center while lifted, then lower in short feedback segments to account for tracking lag.
        for _ in range(2):
            s = env.sample()
            target = env.eef_position() + np.r_[env.goal_xy-s['center_xyz'][:2], 0.]
            move(target, 20, 'center', dwell=5)
        for _ in range(4):
            s = env.sample()
            dz = max(-.005, env.table_z+.0002-s['bottom_z'])
            delta = np.r_[np.clip(env.goal_xy-s['center_xyz'][:2], -.001, .001), min(0., dz)]
            move(env.eef_position()+delta, 15, 'lower', dwell=5)
        hold = np.r_[env.eef_position(), env.eef_rotation().as_rotvec(), 1.]
        for _ in range(42):
            step(hold, 'hold')
        opened = hold.copy()
        opened[-1] = -1
        for _ in range(20):
            step(opened, 'open')
        move(env.eef_position()+[0, 0, .12], 50, 'retreat', grip=-1, dwell=40)
        env.observe_step = None
        actions = np.asarray(actions)
        trace = {k: np.asarray([f[k] for f in frames]) for k in frames[0]}
        observations = {k: np.asarray([o[k] for o in obs]) for k in obs[0]}
        score = qualify(trace, prior, checks, criteria, actions)
        # Replay every executed action from the same physics/controller snapshot.
        # Compare all saved pre/post control observations, not only the final pose.
        env.restore(initial)
        max_error = 0.
        for i in range(len(actions)+1):
            actual = observation(env)
            max_error = max(max_error, max(float(np.max(np.abs(actual[k]-observations[k][i]))) for k in actual))
            if i < len(actions):
                env.step(actions[i])
        if max_error > 1e-10:
            raise ValueError(f'Deterministic action replay failed: {max_error}')
        native = np.column_stack([actions[:, :3], Rotation.from_rotvec(actions[:, 3:6]).as_matrix()[:, :2].reshape(-1, 6), actions[:, 6]])
        np.savez_compressed(directory / 'episode.npz', **{'obs_'+k: v for k, v in observations.items()},
                            controller_action=actions, native_action=native, stage=np.asarray(stages),
                            prior=prior, neighbor_reference=env.reference, initial_physics=initial['physics'])
        np.savez_compressed(directory / 'trace.npz', **trace)
        receipt.update(**score, replay_max_abs=max_error, wall_seconds=time.monotonic()-start,
                       sha256={name: digest(directory/name) for name in ('episode.npz', 'trace.npz')})
        save(directory / 'qualification.json', receipt)
        return receipt
    finally:
        env.close()


def validate_export(study, plan):
    records, examples = [], {'train': [], 'validation': [], 'development': []}
    accepted = []
    for row in plan['layouts']:
        for side in plan['sides']:
            directory = study / 'episodes' / row['layout_id'] / side
            receipt = read(directory / 'qualification.json')
            assert all(receipt[k] == row[k] for k in row) and receipt['side'] == side
            records.append(receipt)
            if 'sha256' not in receipt:
                assert not receipt['accepted'] and not all(receipt['checks'].values())
                continue
            for name, checksum in receipt['sha256'].items():
                assert digest(directory/name) == checksum
            with np.load(directory/'episode.npz', allow_pickle=False) as e, np.load(directory/'trace.npz', allow_pickle=False) as t:
                actions = e['controller_action']
                n = len(actions)
                assert actions.shape == (n, 7) and np.isfinite(actions).all()
                for key in [k for k in e.files if k.startswith('obs_')]:
                    assert len(e[key]) == n+1 and np.isfinite(e[key]).all()
                substeps = round(plan['physics_hz']/plan['control_hz'])
                np.testing.assert_allclose(e['obs_time'], t['t'][::substeps], atol=1e-10, rtol=0)
                score = qualify(t, e['prior'], receipt['checks'], plan['criteria'], actions, 1/plan['physics_hz'])
                assert all(score[k] == receipt[k] for k in score)
                np.testing.assert_allclose(e['native_action'][:, :3], actions[:, :3], atol=1e-12, rtol=0)
                np.testing.assert_allclose(e['native_action'][:, 3:9].reshape(-1, 2, 3),
                                           Rotation.from_rotvec(actions[:, 3:6]).as_matrix()[:, :2], atol=1e-12, rtol=0)
                np.testing.assert_array_equal(e['native_action'][:, 9], actions[:, 6])
                if not score['accepted']:
                    continue
                accepted.append((directory, receipt))
                for i in range(n-7):
                    if np.all(np.isin(e['stage'][i:i+8], ['center', 'lower'])) and np.all(actions[i:i+8, -1] == 1):
                        state = {k: e['obs_'+k][i] for k in OBS_KEYS}
                        x, y = local_training_example(state, actions[i:i+8])
                        examples[row['split']].append((x, y, row['layout_id'], side, i, row['family_id']))
    out = study/'exports'
    out.mkdir(exist_ok=True)
    for split, rows in examples.items():
        if rows:
            np.savez_compressed(out/(split+'_windows.npz'), features=np.stack([r[0] for r in rows]),
                                targets=np.stack([r[1] for r in rows]), layout_id=[r[2] for r in rows],
                                side=[r[3] for r in rows], control_index=[r[4] for r in rows], family_id=[r[5] for r in rows])
    temp_h5 = out/'demonstrations.hdf5.tmp'
    with h5py.File(temp_h5, 'w') as h:
        h.attrs['schema'] = plan['schema']
        h.attrs['protocol_json'] = json.dumps(plan)
        h.attrs['observation_type'] = 'simulator state; no camera frames'
        group = h.create_group('data')
        masks = {split: [] for split in examples}
        for index, (directory, receipt) in enumerate(accepted):
            name = f'demo_{index}'
            masks[receipt['split']].append(name.encode())
            g = group.create_group(name)
            with np.load(directory/'episode.npz', allow_pickle=False) as e:
                g.attrs['num_samples'] = len(e['controller_action'])
                g.attrs['qualification_json'] = json.dumps(receipt)
                g.create_dataset('actions', data=e['controller_action'], compression='gzip')
                g.create_dataset('native_actions', data=e['native_action'], compression='gzip')
                g.create_dataset('stage', data=e['stage'].astype('S'), compression='gzip')
                for key in [k for k in e.files if k.startswith('obs_')]:
                    g.create_dataset('obs/'+key[4:], data=e[key][:-1], compression='gzip')
                    g.create_dataset('next_obs/'+key[4:], data=e[key][1:], compression='gzip')
        for split, names in masks.items():
            h.create_dataset('mask/'+split, data=np.asarray(names, dtype='S'))
    temp_h5.replace(out/'demonstrations.hdf5')
    failures = Counter(k for r in records for k, value in r.get('gates', r['checks']).items() if not value)
    summary = dict(registered=len(plan['layouts'])*2, completed=len(records), accepted=len(accepted),
                   rejected=len(records)-len(accepted),
                   accepted_by_split=dict(Counter(r['split'] for _, r in accepted)),
                   accepted_families_by_split={s: len({r['family_id'] for _, r in accepted if r['split']==s}) for s in examples},
                   windows_by_split={s: len(r) for s, r in examples.items()},
                   accepted_control_steps=sum(r['control_steps'] for _, r in accepted),
                   collection_wall_seconds=sum(r['wall_seconds'] for r in records),
                   failed_gates=dict(failures), protocol_sha256=digest(study/'protocol.json'),
                   exports_sha256={p.name: digest(p) for p in out.iterdir() if p.is_file()},
                   validation='All recorded traces rescored; action/observation shapes, timing, rotations, hashes and family assignments checked. Every eligible episode replayed.')
    save(study/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['pilot', 'register', 'collect', 'validate'])
    parser.add_argument('--study', type=Path)
    parser.add_argument('--families', type=int, default=50)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        raise ValueError('Expected 0 <= shard < shards')
    study = (args.study or (DEFAULT if args.phase != 'pilot' else DEFAULT.with_name(DEFAULT.name+'_pilot'))).resolve()
    if args.phase == 'validate':
        validate_export(study, read(study/'protocol.json'))
        return
    plan = read(study/'protocol.json') if study.exists() else make_plan(study, 2 if args.phase=='pilot' else args.families, args.phase=='pilot')
    if plan['provenance'] != provenance():
        raise ValueError('Registered code/runtime/assets changed; use a new study directory.')
    if args.phase == 'register':
        print('Registered', len(plan['layouts'])*2, 'attempts:', study, flush=True)
        return
    if args.phase == 'collect' and len(plan['layouts']) != args.families:
        raise ValueError('Requested family count differs from registration')
    for index, row in enumerate(plan['layouts']):
        if index % args.shards != args.shard:
            continue
        for side in plan['sides']:
            directory = study/'episodes'/row['layout_id']/side
            if (directory/'qualification.json').exists():
                continue
            directory.mkdir(parents=True, exist_ok=True)
            receipt = collect_one(row, side, directory, plan['criteria'])
            print(row['layout_id'], side, row['split'], 'accepted' if receipt['accepted'] else 'REJECTED',
                  {k:v for k,v in receipt.get('gates', receipt['checks']).items() if not v},
                  round(receipt['wall_seconds'], 2), flush=True)
    if args.shards == 1:
        validate_export(study, plan)


if __name__ == '__main__':
    main()
