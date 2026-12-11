"""Run original-size three-tile insertion with a shared, visually grounded pickup."""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np

from episode_record import EpisodeRecord
from gate_runner import setup
from grasp_xy import GraspCorridor
from pick_study import stage_instruction
from policy_io import ActorClient, CHECKPOINT, SETTLE_ACTION, prepare_observation, sample_seed
from shared_pick import (ApproachConfig, PointUnavailable, RobotApproach, camera_calibration,
                         current_session_point, pixel_at_top)
from shared_pick_run import pickup_outcome, write


PICK_QUESTION = (
    "Find the single loose incoming upright mahjong tile, separated from the pair standing "
    "beside the blue destination. Click the center of its small horizontal TOP face. "
    "Use pixel centers on this full 768 x 768 view, origin top left, x right and y down. "
    'Return only {"visible":true,"u":NUMBER,"v":NUMBER} or {"visible":false} if uncertain.'
)
PLACE = "Place the held mahjong tile upright in the gap between the two standing tiles."


def held_state(monitor):
    """A current, contiguous grasp, clear of the table and with both protected tiles upright."""
    acc = monitor.accumulator
    row = acc.records[-1]
    i = monitor.spec.object_names.index("incoming")
    elapsed = 0. if acc.grasp_start is None else row["t"] - acc.grasp_start
    clearance = float(row["bottom_z"][i] - row["table_z"])
    summary = monitor.summary()
    valid = (row["pad_contacts"][i].all() and not row["base_on_table"][i] and
             elapsed >= monitor.spec.criteria["grasp_duration_s"] - 1e-9 and
             clearance >= monitor.spec.criteria["lift_clearance_m"] and summary["lifted"] and
             not summary["protected_fallen"])
    return bool(valid), dict(clearance_m=clearance, contiguous_grasp_s=float(elapsed),
                             both_pads=bool(row["pad_contacts"][i].all()),
                             protected_fallen=list(summary["protected_fallen"]))


def open_attempt(root, stem, meta):
    parent = root / "episodes"
    receipts = sorted(parent.glob(stem + "-*/result.json"))
    if any(json.loads(f.read_text())["status"] in ("SUCCESS", "FAILED") for f in receipts):
        return None
    if list(parent.glob("." + stem + "-*.pending")):
        raise RuntimeError("An unfinished attempt exists for " + stem)
    return EpisodeRecord(parent, stem + "-{:02d}".format(len(receipts) + 1), meta)


def run_direct(root, entry, plan, url):
    meta = dict(entry, condition="gap_direct", start_type="reset", tile_scale=1.0,
                checkpoint=CHECKPOINT, critic_enabled=False, video_fps=20, display_rotate_180=True,
                motion_source="shared_visual_xy_pickup_then_unmodified_pi05_insertion")
    rec = open_attempt(root, "gap-direct-" + entry["layout_id"], meta)
    if rec is None:
        return
    output = dict(meta, success=False, held_root=None, conditional_success=None, script_steps=0,
                  acquisition_policy_steps=0, insertion_policy_steps=0)
    env = actor = mon = spec = None
    status, error = "ERROR", None
    xy_log = []
    try:
        np.random.seed(entry["seed"])
        env, obs, mon, spec = setup(meta)
        output["task_spec"] = spec
        assert list(spec["object_names"]) == ["incoming", "left", "right"]
        assert spec["criteria"]["tile_height_m"] == .040 and spec["criteria"]["tile_mass_kg"] == .035
        t0 = float(env.sim.data.time)

        def now():
            return float(env.sim.data.time) - t0

        def step(action, phase):
            nonlocal obs
            obs, _, _, _ = env.step(action.tolist())
            rec.frame(obs, action, phase, now(), mon.summary(), env.get_sim_state())

        rec.frame(obs, None, "reset", 0., mon.summary(), env.get_sim_state())
        for _ in range(plan["settle_steps"]):
            step(SETTLE_ACTION, "dummy")
        cfg = ApproachConfig(**plan["approach"])
        cal = camera_calibration(env)
        write(rec.pending / "calibration.json", cal)
        answer = current_session_point(obs, root / "inbox", rec.pending, question=PICK_QUESTION)
        top = pixel_at_top(answer, cal, plan["tile_height_m"], cfg)
        write(rec.pending / "task_inputs.json", dict(
            location=dict(source="current_session_visual_point", role="incoming_top", pixel=answer,
                          world_m=top.tolist(), reference_plane="upright_top"),
            subgoal=dict(source="registered_task_and_physical_grasp_stage", vlm_output=None),
            constraints=dict(source="registered_task", protected=entry["protected"], vlm_output=None)))
        servo = RobotApproach(env.robots[0], env.sim, top, cfg)
        for _ in range(cfg.max_steps):
            a = servo.command()
            if a is None:
                break
            step(a, "open_" + servo.phase)
            output["script_steps"] += 1
        if not servo.ready:
            raise PointUnavailable("preposition_timeout")
        obs = env.env._get_observations(force_update=True)
        output["pick_handoff"] = dict(time_s=now(), frame_index=len(rec.frames)-1)
        corridor = GraspCorridor(servo, top, plan["grasp_corridor"])
        actor = ActorClient(url)
        output["server"] = actor.metadata
        while True:
            before = mon.summary()
            if output["held_root"] is None and not corridor.active:
                qualified, detail = held_state(mon)
                if qualified and pickup_outcome(mon.arrays(), before, spec)["upright_lift"]:
                    output["held_root"] = dict(detail, frame_index=len(rec.frames)-1,
                                               decision=len(rec.decisions), time_s=now())
                    write(rec.pending / "held_root.json", output["held_root"])
            insertion = output["held_root"] is not None
            progress_key = "insertion_policy_steps" if insertion else "acquisition_policy_steps"
            limit = plan["insertion_budget"] if insertion else plan["acquisition_budget"]
            if output[progress_key] >= limit:
                output["termination"] = "insertion_budget" if insertion else "no_qualified_held_state"
                break
            prompt = PLACE if insertion else stage_instruction("B", spec["language"], before)
            inputs = prepare_observation(obs, prompt)
            decision = len(rec.decisions)
            seed = sample_seed(entry["seed"], decision)
            chunk, noise, seconds = actor.infer(inputs, seed)
            phase = "direct_insertion" if insertion else "guided_pickup"
            rec.decision(inputs, chunk, noise=noise, seed=seed, sim_state=env.get_sim_state(),
                         sim_seconds=now(), metadata=dict(phase=phase, candidate=0, prefix=plan["prefix"],
                                                          inference_seconds=seconds))
            for j, proposed in enumerate(chunk[:min(plan["prefix"], limit-output[progress_key])]):
                applied = proposed
                if not insertion:
                    applied, changed = corridor.action(proposed)
                    xy_log.append(dict(decision=decision, offset=j, active=corridor.active,
                                       changed=changed, proposed=proposed.tolist(), applied=applied.tolist()))
                step(applied, phase)
                output[progress_key] += 1
                if insertion and mon.summary()["success"]:
                    output["success"] = True
                    output["termination"] = "stable_gap_insert"
                    break
            if output["success"]:
                break
        status = "SUCCESS" if output["success"] else "FAILED"
    except PointUnavailable as exc:
        output["termination"], status = str(exc), "FAILED"
    except Exception:
        error = traceback.format_exc()
    finally:
        if mon is not None:
            output["physical"] = mon.summary()
            trace = mon.arrays()
            np.savez_compressed(rec.pending / "physical_trace.npz", **trace)
            output["pickup"] = pickup_outcome(trace, output["physical"], spec)
        if output["held_root"] is not None:
            output["conditional_success"] = output["success"]
        write(rec.pending / "horizontal_guidance.json", xy_log)
        if actor is not None:
            actor.close()
        if env is not None:
            env.close()
        folder = rec.finalize(output, status, error)
    receipt = json.loads((folder / "result.json").read_text())
    print(json.dumps(dict(episode=folder.name, status=receipt["status"], held=output["held_root"],
                          success=output["success"], error=receipt["errors"])), flush=True)
    if receipt["status"] == "ERROR":
        raise RuntimeError("See archived technical error in " + folder.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("layouts", nargs="+")
    p.add_argument("--url", default="ws://host.docker.internal:8036")
    args = p.parse_args()
    protocol = json.loads((args.root / "protocol.json").read_text())
    entries = {e["layout_id"]:e for e in protocol["entries"]}
    for name in args.layouts:
        run_direct(args.root, entries[name], protocol, args.url)
