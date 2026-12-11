"""Convert archived E training states with original LIBERO sensors. This never steps the environment."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np


def convert(source, output):
    from policy_io import axis_angle
    from row_scene import make

    layouts = json.loads((source / 'protocol.json').read_text())['families']
    inventory = []
    output.mkdir(exist_ok=True, parents=True)
    for layout in layouts:
        if layout['split'] != 'train':
            continue
        family = layout['family']
        archive = source / 'families' / family
        result = json.loads((archive / 'source.json').read_text())
        assert result['checks']['insertion']['placed_stable']
        with np.load(archive / 'source.npz', allow_pickle=False) as data:
            commands, phases, snapshots = data['actions'], data['phases'], data['states']
        start = next(i for i, phase in enumerate(phases) if phase != 'reset')
        stop = next(i for i, phase in enumerate(phases) if phase.startswith('close_'))
        assert len(snapshots) == len(commands) + 1
        env, _ = make(layout, source)
        try:
            sensors = env.env._observables
            states = []
            for snapshot in snapshots[start:stop]:
                env.set_state(snapshot)
                env.sim.forward()
                xyz, quat, finger = [sensors[name]._sensor({}) for name in
                                     ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')]
                states.append(np.concatenate((xyz, axis_angle(quat), finger)))
        finally:
            env.close()
        robot = np.asarray(states, np.float32)
        assert robot.shape == (stop - start, 8) and np.isfinite(robot).all()
        dest = output / family
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest / 'motor.npz', state=robot, actions=commands[start:stop].astype(np.float32),
                            phase=phases[start:stop], video_frame=np.arange(start, stop))
        shutil.copyfile(archive / 'source.mp4', dest / 'source.mp4')
        full = layout['prompt']
        suffix = ' and close the row.'
        if not full.endswith(suffix):
            raise ValueError('Inspect the E instruction before trimming its compaction clause')
        inventory.append(dict(family=family, split='train', stage_start=start, stage_end_exclusive=stop,
                              steps=stop-start, prompt=full[:-len(suffix)] + '.', original_prompt=full,
                              prompt_source='historical instruction with the trailing compaction clause removed',
                              file=family+'/motor.npz', video=family+'/source.mp4'))
        print(family, stop - start, flush=True)
    (output / 'index.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in inventory))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
