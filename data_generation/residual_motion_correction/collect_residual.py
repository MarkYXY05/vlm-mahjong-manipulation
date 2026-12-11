"""Actual matched native pickups and separately tagged controlled interventions.

Uses the previously recorded visual point only after an exact settled-image
match. All features are pre-action robot/VLM quantities; outcome geometry is
recorded by the original native monitor and never supplied to the residual.
"""
import argparse
import json
from pathlib import Path
import traceback
import zlib

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from gap_branches import movie_frame
from gap_development import held_state
from grasp_xy import GraspCorridor
from policy_io import ActorClient, SETTLE_ACTION, prepare_observation, sample_seed
from shared_pick import ApproachConfig, RobotApproach, camera_calibration, pixel_at_top
from task_two_slot_v2 import setup

PROMPT = "Pick up the upright mahjong tile."


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False,
                               default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)) + "\n")
    temp.replace(path)


def receipt(path):
    value = Path(path).read_bytes()
    return dict(bytes=len(value), crc32="%08x" % zlib.crc32(value))


def controller_dict(ctrl):
    return dict(use_delta=bool(ctrl.use_delta), input_min_xy=np.asarray(ctrl.input_min[:2]).tolist(),
                input_max_xy=np.asarray(ctrl.input_max[:2]).tolist(),
                output_min_xy_m=np.asarray(ctrl.output_min[:2]).tolist(),
                output_max_xy_m=np.asarray(ctrl.output_max[:2]).tolist())


def input8(pad, target, proposed, now, previous, previous_t):
    velocity = np.zeros(2) if previous is None else (pad[:2] - previous[:2]) / (now - previous_t)
    return np.r_[pad - target, velocity, proposed[:2], proposed[6]]


def add_recorded_pad(mon, env):
    """Read extra pad coordinates from the monitor's isolated audit MjData."""
    pads = [[env.sim.model.geom_name2id(n) for n in env.robots[0].gripper.important_geoms[k]]
            for k in ("left_fingerpad", "right_fingerpad")]
    original = mon.sample
    def sample():
        row = original()
        row["pad_midpoint_world_m"] = np.mean([mon.audit_data.geom_xpos[p].mean(axis=0) for p in pads], axis=0)
        return row
    mon.sample = sample
    for row in mon.accumulator.records:
        row["pad_midpoint_world_m"] = np.mean([mon.audit_data.geom_xpos[p].mean(axis=0) for p in pads], axis=0)


def outcomes(mon, handoff_t, target, robot_base):
    physical = mon.summary(); trace = mon.arrays(); events = physical["first_event_seconds"]
    fall = events.get("fall:incoming"); grasp = events.get("grasped"); lift = events.get("lifted")
    direct = lift is not None and (fall is None or fall > lift)
    def contact(mask):
        indexes = np.flatnonzero(mask & (trace["t"] >= handoff_t - 1e-9))
        if not len(indexes): return None
        i = int(indexes[0]); q = trace["quaternions"][i, 0]; w, x, y, z = q
        up = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
        top = trace["positions"][i, 0] + .020*up
        delta = trace["pad_midpoint_world_m"][i] - top
        radial = trace["positions"][0, 0, :2] - np.asarray(robot_base)[:2]
        radial /= np.linalg.norm(radial)
        return dict(time_s=float(trace["t"][i]-trace["t"][0]),
                    time_from_handoff_s=float(trace["t"][i]-handoff_t),
                    pad_minus_actual_tile_top_xyz_m=delta.tolist(),
                    signed_world_x_m=float(delta[0]), absolute_world_x_m=float(abs(delta[0])),
                    signed_away_from_robot_base_m=float(delta[:2] @ radial),
                    pad_minus_vlm_top_xyz_m=(trace["pad_midpoint_world_m"][i]-target).tolist())
    current_held, current_details = held_state(mon)
    return dict(direct_upright_lift=bool(direct), direct_lift=bool(direct),
                upright_before_grasp=bool(grasp is not None and (fall is None or fall > grasp)),
                fell_before_grasp=bool(fall is not None and (grasp is None or fall <= grasp)),
                fell_then_lifted=bool(fall is not None and lift is not None and fall <= lift),
                incoming_ever_fallen=physical["incoming_fallen"],
                protected_fallen=physical["protected_fallen"],
                direct_protected_lift=bool(direct and not physical["protected_fallen"]),
                grasped=physical["grasped"], lifted=physical["lifted"], current_held=current_held,
                current_held_details=current_details, first_event_seconds=events,
                first_robot_contact=contact(trace["robot_contact"][:, 0]),
                first_pad_contact=contact(trace["pad_contacts"][:, 0].any(axis=1)),
                no_robot_contact=not bool(trace["robot_contact"][:, 0].any()),
                empty_grasp=not physical["grasped"], physical=physical,
                primary_rule="Original sustained physical side-support fall; no new instantaneous tilt cutoff")


def update_dataset(out):
    episodes = []
    for result in sorted((out / "episodes").glob("*/*/outcome.json")):
        meta = read(result)
        if meta.get("source_kind") not in ("geometric_imitation", "residual_intervention"):
            continue
        episodes.append({k: meta[k] for k in ("family_id", "episode_id", "split", "source_kind", "root_id", "branch_id") if k in meta})
        tuples = result.parent/"tuples_velocity_v2.jsonl"
        if not tuples.exists(): tuples = result.parent/"tuples.jsonl"
        episodes[-1].update(tuples=str(tuples.relative_to(out)),
                            outcome=str(result.relative_to(out)))
    write(out/"dataset.json", dict(schema="grasp_residual_motion_correction_dataset_v1", episodes=episodes))


def run_episode(out, plan, entry, method, checkpoint=None, residual_cap=None,
                source_run=None, intervention_xy=None):
    """Each execution resets and repeats the identical physical preposition."""
    case = entry["case_id"]; folder = out/"episodes"/method/case
    if (folder/"outcome.json").exists(): return
    if folder.exists(): raise RuntimeError("Incomplete attempt preserved; choose a recovery suffix: " + str(folder))
    folder.mkdir(parents=True); (folder/"queries").mkdir(); (folder/"wrist").mkdir()
    source = Path(plan["source_study"])/"episodes"/case
    config = read(plan["pickup_protocol"])
    is_intervention = source_run is not None
    kind = "residual_intervention" if is_intervention else ("geometric_imitation" if method == "geometry" else "closed_loop_comparison")
    env = actor = video = None; rows = []; actions = []; phases = []; queries = []
    target = None; robot_base = None; handoff_t = None; root = None; last_pad = last_t = None
    info = dict(family_id=entry["family_id"], episode_id=method+"/"+case, split=entry["split"],
                source_kind=kind, method=method, seed=entry["seed"], case_id=case, start_type="reset_with_shared_visual_preposition",
                point_source=str(source/"localization.json"), point_source_receipt=receipt(source/"localization.json"),
                residual_cap_m=residual_cap, root_id=case+"-first_low_precontact_query" if is_intervention else None,
                branch_id=method if is_intervention else None)
    try:
        np.random.seed(entry["seed"]); env, obs, mon, spec = setup(entry); add_recorded_pad(mon, env)
        t0 = float(env.sim.data.time)
        video = imageio.get_writer(str(folder/"review.mp4"), fps=20, codec="libx264", macro_block_size=1)
        video.append_data(movie_frame(obs))
        def step(command, phase):
            nonlocal obs
            command = np.asarray(command, float)
            obs, _, _, _ = env.step(command.tolist())
            actions.append(command.copy()); phases.append(phase); video.append_data(movie_frame(obs))
        for _ in range(config["settle_steps"]): step(SETTLE_ACTION, "settle")
        with Image.open(source/"pointing/point_native_raw.png") as picture:
            np.testing.assert_array_equal(obs["agentview_image"], np.asarray(picture))
        saved = read(source/"localization.json")
        target = np.asarray(saved["incoming_top_world_estimate"], float)
        cfg = ApproachConfig(**config["approach"]); cal = camera_calibration(env); robot_base = cal["base_xyz"]
        recomputed = pixel_at_top(saved["points"]["incoming"], cal, .040, cfg)
        np.testing.assert_allclose(recomputed, target, atol=1e-12, rtol=0)
        info.update(exact_source_rgb=True, target_top_world_m=target.tolist(), target_reprojection_max_abs=float(np.max(np.abs(recomputed-target))))
        servo = RobotApproach(env.robots[0], env.sim, target, cfg)
        for _ in range(cfg.max_steps):
            command = servo.command()
            if command is None: break
            step(command, "preposition_"+servo.phase)
        if not servo.ready: raise RuntimeError("preposition_timeout")
        obs = env.env._get_observations(force_update=True)
        handoff_t = float(env.sim.data.time); handoff_action_count = len(actions)
        handoff = dict(physics=env.get_sim_state().copy(), fixed=obs["agentview_image"], wrist=obs["robot0_eye_in_hand_image"])
        np.savez_compressed(folder/"handoff.npz", **handoff)
        reference = out/"episodes"/"geometry"/case/"handoff.npz"
        if method != "geometry" and reference.exists():
            with np.load(reference) as z:
                for k, v in handoff.items(): np.testing.assert_array_equal(v, z[k])
            info["exact_shared_handoff"] = True
        corridor = GraspCorridor(servo, target, config["grasp_corridor"])
        ctrl = controller_dict(env.robots[0].controller)
        info.update(controller=ctrl, handoff_time_s=handoff_t-t0, handoff_action_count=handoff_action_count)
        policy = None
        if checkpoint is not None:
            from residual_motion_correction import ResidualPolicy
            policy = ResidualPolicy.load(checkpoint, device="cpu")
            info.update(checkpoint=str(checkpoint), checkpoint_receipt=receipt(checkpoint))
        if method not in ("geometry", "motor") and not is_intervention and policy is None:
            raise ValueError("Residual comparison requires an explicit saved checkpoint")
        if policy is not None and residual_cap is None:
            raise ValueError("Explicit authorized residual cap is required")
        source_root = read(Path(source_run)/"intervention_root.json") if is_intervention else None
        replay = None
        if is_intervention:
            with np.load(Path(source_run)/"trajectory.npz") as z: replay = z["actions"].copy()
        actor = ActorClient(plan["actor_url"]); info["actor"] = actor.metadata
        tick = 0; decision = 0; root_tick = None
        while tick < config["acquisition_budget"]:
            if not corridor.active and held_state(mon)[0]:
                info["termination"] = "qualified_held_after_corridor"; break
            pad, _ = servo.pad_pose()
            is_replaying = is_intervention and tick < source_root["control_tick"]
            root_now = is_intervention and tick == source_root["control_tick"]
            inp = prepare_observation(obs, PROMPT); seed = sample_seed(entry["seed"], decision)
            if is_replaying or root_now:
                with np.load(Path(source_run)/"queries"/("%03d.npz" % decision)) as z:
                    chunk = z["chunk"].copy(); noise = z["noise"].copy()
                    if root_now:
                        np.testing.assert_allclose(env.get_sim_state(), z["physics"], atol=1e-10, rtol=0)
                        np.testing.assert_array_equal(inp["observation/image"], z["fixed_rgb"])
                        np.testing.assert_array_equal(inp["observation/wrist_image"], z["wrist_rgb"])
                        # The immediately preceding pad/time came from this
                        # branch's actual reset-to-root replay, not another arm.
                        info["exact_branch_root"] = True; root_tick = tick
            elif decision == 0 and method != "geometry" and reference.exists():
                # The common-start comparison shares the actual original first
                # sampled block; later queries use paired seeds on live views.
                with np.load(reference.parent/"queries/000.npz") as z:
                    np.testing.assert_array_equal(inp["observation/image"], z["fixed_rgb"])
                    np.testing.assert_array_equal(inp["observation/wrist_image"], z["wrist_rgb"])
                    chunk = z["chunk"].copy(); noise = z["noise"].copy()
                info["exact_shared_first_chunk"] = True
            else: chunk, noise, _ = actor.infer(inp, seed)
            np.savez_compressed(folder/"queries"/("%03d.npz" % decision), chunk=chunk, noise=noise,
                seed=np.int64(seed), physics=env.get_sim_state().copy(), fixed_rgb=inp["observation/image"],
                wrist_rgb=inp["observation/wrist_image"], robot_state=inp["observation/state"], control_tick=tick)
            if root is None and method == "geometry" and tick > 0 and pad[2]-target[2] <= .025 and not mon.accumulator.records[-1]["robot_contact"][0]:
                root = dict(control_tick=tick, decision=decision, global_action_count=len(actions),
                            pad_height_above_vlm_top_m=float(pad[2]-target[2]), rule="First post-handoff policy query at <=25mm above VLM top and no incoming robot contact")
                write(folder/"intervention_root.json", root)
            for offset, proposed in enumerate(chunk[:min(5, config["acquisition_budget"]-tick)]):
                proposed = np.asarray(proposed).copy(); pad, _ = servo.pad_pose(); now = float(env.sim.data.time)
                geometric, _ = corridor.action(proposed)
                active = bool(corridor.active)
                prefix = is_intervention and root_tick is not None and root_tick <= tick < root_tick+5
                diagnostic = None
                if is_replaying:
                    applied = replay[handoff_action_count+tick].copy()
                    np.testing.assert_array_equal(applied, geometric)
                elif is_intervention and not prefix:
                    applied = geometric
                elif method == "geometry" or (prefix and method.endswith("geometry")):
                    applied = geometric
                elif method == "motor" or (prefix and method.endswith("zero")) or not active:
                    applied = proposed.copy()
                else:
                    x = input8(pad, target, proposed, now, last_pad, last_t)
                    applied, diagnostic = policy.apply(proposed, x, ctrl, max_correction_m=residual_cap)
                    if prefix and intervention_xy is not None:
                        scale = (np.asarray(ctrl["output_max_xy_m"])-ctrl["output_min_xy_m"])/(np.asarray(ctrl["input_max_xy"])-ctrl["input_min_xy"])
                        delta = (np.asarray(applied[:2])-proposed[:2])*scale + np.asarray(intervention_xy)
                        if np.linalg.norm(delta) > residual_cap: delta *= residual_cap/np.linalg.norm(delta)
                        applied[:2] = np.clip(proposed[:2]+delta/scale, ctrl["input_min_xy"], ctrl["input_max_xy"])
                        diagnostic = dict(imitation_base=diagnostic,
                                          intervention_offset_m=list(intervention_xy),
                                          final_applied_delta_native=(applied[:2]-proposed[:2]).tolist())
                applied = np.asarray(applied).copy()
                np.testing.assert_array_equal(applied[2:], proposed[2:])
                if not is_replaying:
                    wrist_path = "wrist/%04d.png" % tick
                    Image.fromarray(obs["robot0_eye_in_hand_image"]).save(folder/wrist_path)
                    row = dict(family_id=entry["family_id"], episode_id=info["episode_id"], split=entry["split"],
                               source_kind=kind, root_id=info["root_id"], branch_id=info["branch_id"],
                               decision=decision, offset=offset, control_tick=tick, time_s=now,
                               pad_world_m=pad.tolist(), target_top_world_m=target.tolist(),
                               previous_pad_world_m=None if last_pad is None else last_pad.tolist(),
                               previous_time_s=last_t, proposed=proposed.tolist(), applied=applied.tolist(),
                               corridor_active=active, policy_command=True, phase="pickup_motor",
                               intervention_prefix=bool(prefix), controller=ctrl,
                               wrist_frame_path=wrist_path, wrist_frame_time_s=now,
                               diagnostic=diagnostic)
                    rows.append(row)
                last_pad = pad.copy(); last_t = now
                step(applied, "intervention" if prefix else "pickup_motor"); tick += 1
            decision += 1
        info.setdefault("termination", "acquisition_budget")
        info.update(policy_steps=tick, prepared=True, intervention_xy_m=intervention_xy,
                    intervention_executed_steps=sum(r["intervention_prefix"] for r in rows))
    except Exception:
        info.update(termination="error", error=traceback.format_exc(), prepared=handoff_t is not None)
        print(info["error"], flush=True)
    finally:
        if video is not None: video.close()
        if env is not None:
            if handoff_t is not None: info.update(outcomes(mon, handoff_t, target, robot_base))
            np.savez_compressed(folder/"physics.npz", **mon.arrays())
            np.savez_compressed(folder/"trajectory.npz", actions=np.asarray(actions), phases=np.asarray(phases))
            env.close()
        if actor is not None: actor.close()
        with (folder/"tuples.jsonl").open("w") as stream:
            for row in rows: stream.write(json.dumps(row, allow_nan=False, default=lambda v: v.tolist() if hasattr(v,"tolist") else v)+"\n")
        write(folder/"outcome.json", info); update_dataset(out)
    print(json.dumps({k:info.get(k) for k in ("episode_id", "split", "termination", "policy_steps", "direct_upright_lift", "protected_fallen")}), flush=True)
    if info["termination"] == "error": raise RuntimeError("Archived execution error in " + str(folder))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path); p.add_argument("--method", required=True)
    p.add_argument("--cases", nargs="+"); p.add_argument("--checkpoint", type=Path)
    p.add_argument("--residual-cap-m", type=float); p.add_argument("--source-run", type=Path)
    p.add_argument("--intervention-xy-m", nargs=2, type=float)
    a = p.parse_args(); plan = read(a.out/"plan.json")
    entries = plan["entries"]
    if a.cases:
        unknown = set(a.cases)-{e["case_id"] for e in entries}
        if unknown: raise ValueError("Unregistered cases: " + repr(unknown))
        entries = [e for e in entries if e["case_id"] in a.cases]
    for entry in entries:
        run_episode(a.out, plan, entry, a.method, a.checkpoint, a.residual_cap_m, a.source_run, a.intervention_xy_m)


if __name__ == "__main__": main()
