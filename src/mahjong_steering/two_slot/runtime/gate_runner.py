"""Run the preregistered, from-reset OpenPI pilot and retain every formal attempt."""
import argparse
from collections import deque
import json
from pathlib import Path
import traceback

import numpy as np

from episode_record import EpisodeRecord, aggregate_review
from native_monitor import NativePickMonitor
from policy_io import ActorClient, CHECKPOINT, SETTLE_ACTION, prepare_observation, sample_seed
from task_native import TASK_IDS, make_native_task


SOUP = "pick_up_the_alphabet_soup_and_place_it_in_the_basket"
BOWL = "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate"
RELEASED = {1: ("libero_object", SOUP, "alphabet_soup_1", "basket_1"),
            11: ("libero_spatial", BOWL, "akita_black_bowl_1", "plate_1")}


def released_env(layout_id, gate=1):
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite_name, task_name, _, _ = RELEASED[gate]
    suite = benchmark.get_benchmark_dict()[suite_name]()
    index = suite.get_task_names().index(task_name)
    task = suite.get_task(index)
    initial = suite.get_task_init_states(index)[layout_id]
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(index),
                             camera_heights=256, camera_widths=256)
    env.seed(7)
    return env, initial, task.language


def setup(entry):
    if entry["gate"] in RELEASED:
        suite_name, task, target, receptacle = RELEASED[entry["gate"]]
        env, initial, language = released_env(entry["layout_id"], entry["gate"])
        env.reset()
        obs = env.set_init_state(initial)
        monitor = NativePickMonitor(env, target, receptacle)
        spec = dict(task_id=task, suite=suite_name, init_state=entry["layout_id"], language=language,
                    target=target, receptacle=receptacle)
    else:
        env, custom = make_native_task(TASK_IDS[entry["gate"] - 2], entry["seed"], entry["layout"], tile_scale=entry.get("tile_scale", 1.0))
        obs = env.reset()
        monitor = env.physical_monitor
        spec = custom.as_dict()
    return env, obs, monitor, spec


def read_receipts(root):
    return [json.loads(f.read_text()) for f in root.glob("*/result.json")]


def qualified_counts(rows, gate):
    trials = [r["result"] for r in rows if r["result"].get("gate") == gate
              and r["status"] in ("SUCCESS", "FAILED")]
    layouts = {r["layout_id"] for r in trials}
    successes = {r["layout_id"] for r in trials if r["success"]}
    return len(layouts), len(successes)


def measure(monitor, env, t0, action, phase, native):
    if native:
        monitor.update(env, action, float(env.sim.data.time) - t0, phase=phase)
    else:
        monitor.update(env, action, float(env.sim.data.time))
    return monitor.summary()


def run(entry, registry, root, url, attempt_id):
    native = entry["gate"] in RELEASED
    action_budget = entry.get("action_budget", registry["action_budget"])
    meta = dict(entry, motion_source="pi05_libero", spec_source="human", start_type="reset",
                checkpoint=CHECKPOINT, critic_enabled=False, video_fps=20, display_rotate_180=True)
    recorder = EpisodeRecord(root / "episodes", attempt_id, meta)
    result = dict(meta, success=False, active_steps=0, official_success=False, official_success_step=None)
    env = actor = None
    error = None
    status = "ERROR"
    try:
        np.random.seed(7 if native else entry["seed"])
        env, obs, monitor, spec = setup(entry)
        result["task_spec"] = spec
        t0 = float(env.sim.data.time)
        physical = measure(monitor, env, t0, None, "reset", native)
        recorder.frame(obs, None, "reset", 0.0, physical, env.get_sim_state())
        for _ in range(registry["settle_steps"]):
            obs, _, _, _ = env.step(SETTLE_ACTION.tolist())
            elapsed = float(env.sim.data.time) - t0
            physical = measure(monitor, env, t0, SETTLE_ACTION, "dummy", native)
            recorder.frame(obs, SETTLE_ACTION, "dummy", elapsed, physical, env.get_sim_state())

        actor = ActorClient(url)
        result["server"] = actor.metadata
        plan = deque()
        decision = 0
        while True:
            official_at = result["official_success_step"]
            limit = (official_at + registry["post_official_limit"]) if native and official_at is not None else action_budget
            if not native and result["active_steps"] == action_budget:
                result["physical_at_budget"] = physical
            if not native and "physical_at_budget" in result:
                limit += registry["custom_post_budget_observation_steps"]
            if result["active_steps"] >= limit:
                result["termination"] = "post_official_limit" if native and official_at is not None else "action_budget"
                break
            phase = "post_official" if native and official_at is not None else "policy"
            if not native and result["active_steps"] >= action_budget:
                phase = "post_budget_observation"
            if not plan:
                language = spec["language"]
                condition = entry.get("pick_condition")
                if condition:
                    from pick_study import choose, stage_instruction
                    language = stage_instruction(condition, spec["language"], physical)
                observation = prepare_observation(obs, language)
                if condition:
                    actions, noise, seed, details = choose(condition, env, monitor, actor, observation,
                                                       entry["seed"], decision, physical, registry["execute_prefix"])
                else:
                    seed = sample_seed(entry["seed"], decision)
                    actions, noise, inference_time = actor.infer(observation, seed)
                    details = dict(candidate=0, inference_seconds=inference_time)
                recorder.decision(observation, actions, noise=noise, seed=seed,
                                  sim_state=env.get_sim_state(), sim_seconds=float(env.sim.data.time)-t0,
                                  metadata=dict(phase=phase, prefix=registry["execute_prefix"], **details))
                plan.extend(actions[:registry["execute_prefix"]])
                decision += 1
            action = plan.popleft()
            obs, _, done, _ = env.step(action.tolist())
            result["active_steps"] += 1
            elapsed = float(env.sim.data.time) - t0
            physical = measure(monitor, env, t0, action, phase, native)
            recorder.frame(obs, action, phase, elapsed, physical, env.get_sim_state())
            if native:
                if done and result["official_success_step"] is None and result["active_steps"] <= action_budget:
                    result.update(official_success=True, official_success_step=result["active_steps"])
                if result["official_success"] and all(physical[k] for k in ("grasped", "lifted", "transported", "released")):
                    result.update(success=True, termination="native_success_and_observed_pick_release")
                    break
            elif physical["success"] and result["active_steps"] <= action_budget:
                result.update(success=True, termination="released_stable_and_preserved")
                break
        status = "SUCCESS" if result["success"] else "FAILED"
    except Exception:
        error = traceback.format_exc()
        result["termination"] = "infrastructure_error"
    finally:
        if env is not None:
            latest = monitor.summary()
            result["physical"] = result.get("physical_at_budget", latest)
            result["steps_within_budget"] = min(result["active_steps"], action_budget)
            if "physical_at_budget" in result:
                result["post_budget_physical"] = latest
                result["post_budget_steps"] = result["active_steps"] - action_budget
            try:
                if not native:
                    trace = monitor.arrays()
                    np.savez_compressed(recorder.pending / "physical_trace.npz", **trace)
                    result["physics_samples"] = len(trace["t"])
                env.close()
            except Exception:
                status = "ERROR"
                error = (error or "") + traceback.format_exc()
        if actor is not None:
            try:
                actor.close()
            except Exception:
                # A closed transport cannot change already recorded observations or commands.
                pass
        folder = recorder.finalize(result, status, error)
        aggregate_review(root / "episodes", root / "review")
    receipt = json.loads((folder / "result.json").read_text())
    print(json.dumps(dict(attempt=attempt_id, status=receipt["status"], steps=result["active_steps"],
                          success=result["success"], termination=result["termination"], errors=receipt["errors"])), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--gate", type=int, choices=(1, 11, 2, 3), required=True)
    args = parser.parse_args()
    root = args.root
    registry = json.loads((root / "registry/pilot.json").read_text())
    episodes = root / "episodes"
    episodes.mkdir(exist_ok=True)
    previous = read_receipts(episodes)
    if args.gate in (2, 3):
        n, success = qualified_counts(previous, args.gate - 1)
        needed = 1 if args.gate == 2 else 2
        planned = sum(e["gate"] == args.gate - 1 for e in registry["entries"])
        if n < planned:
            parser.error("Prior gate completed {} of {} layouts, with {} qualifying successes; requires {}.".format(n, planned, success, needed))
        if success < needed:
            reason = dict(gate=args.gate,status="NOT_RUN",prior_gate=args.gate-1,prior_scored=n,
                          prior_successes=success,required_successes=needed,
                          reason="Completed prior pilot did not meet the preregistered transfer criterion.")
            (root / "review" / ("gate{}_not_run.json".format(args.gate))).write_text(json.dumps(reason,indent=2)+"\n")
            print(json.dumps(reason),flush=True)
            return
    if args.gate == 2:
        tabletop, _ = qualified_counts(previous, 11)
        if tabletop < sum(e["gate"] == 11 for e in registry["entries"]):
            parser.error("Complete the matched official tabletop control before the custom tabletop task.")
    for entry in registry["entries"]:
        if entry["gate"] != args.gate:
            continue
        base = "gate{}-{}".format(args.gate, entry["layout_id"])
        matching = [r for r in previous if r["result"].get("gate") == args.gate
                    and r["result"].get("layout_id") == entry["layout_id"]]
        if any(r["status"] in ("SUCCESS", "FAILED") for r in matching):
            continue
        if list(episodes.glob("." + base + "-*.pending")):
            parser.error("A partial attempt needs recovery: " + base)
        receipt = run(entry, registry, root, args.url, base + "-{:02d}".format(len(matching) + 1))
        if receipt["status"] == "ERROR":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
