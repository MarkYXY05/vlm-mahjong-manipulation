"""Paired insertion from an actual held root after visual pointing to the tabletop gap."""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np

from gap_development import PLACE, held_state, open_attempt
from gap_replay import read_json, replay_query
from policy_io import ActorClient, prepare_observation, sample_seed
from shared_pick import ApproachConfig, PointUnavailable, RobotApproach, camera_calibration, current_session_point, pixel_at_top
from shared_pick_run import pickup_outcome, write


GAP_QUESTION = (
    "Look at the fixed-camera image. Point to the center of the tabletop opening BETWEEN the two "
    "standing row tiles, at table-surface height in the blue destination area. Ignore the tile "
    "held by the arm. Coordinates are pixel centers on this 768 x 768 display, origin top left, "
    'x right and y down. Return only {"visible":true,"u":NUMBER,"v":NUMBER} or {"visible":false} if uncertain.'
)


def held_hover(servo, gap_world, config):
    """Lift the held gripper clear and translate above the observed gap. No scripted descent."""
    start, _ = servo.pad_pose()
    z = max(start[2], gap_world[2] + config["min_pad_height_above_table_m"])
    ctrl = servo.robot.controller
    if not ctrl.use_delta:
        raise ValueError("Expected native OSC delta control")
    lo, hi = np.asarray(ctrl.output_min[:3]), np.asarray(ctrl.output_max[:3])
    il, ih = np.asarray(ctrl.input_min[:3]), np.asarray(ctrl.input_max[:3])
    xy_travel = False
    dwell = 0
    for _ in range(config["max_steps"]):
        pad, _ = servo.pad_pose()
        if pad[2] >= z - config["tolerance_m"]:
            xy_travel = True
        target = np.r_[gap_world[:2] if xy_travel else start[:2], z]
        delta = target - pad
        distance = np.linalg.norm(delta)
        dwell = dwell + 1 if xy_travel and distance <= config["tolerance_m"] else 0
        if dwell >= config["dwell_steps"]:
            return
        if distance > config["step_m"]:
            delta *= config["step_m"] / distance
        xyz = il + (np.clip(delta, lo, hi) - lo)*(ih-il)/(hi-lo)
        yield np.r_[xyz, 0., 0., 0., 1.], "held_hover_travel" if xy_travel else "held_hover_raise"
    raise PointUnavailable("held_hover_timeout")


def run(root, entry, plan, url):
    source_base = root.parent / plan["direct_batch"] / "episodes"
    sources = [(p.parent, read_json(p)) for p in source_base.glob("gap-direct-"+entry["layout_id"]+"-*/result.json")]
    sources = [(p, r["result"]) for p,r in sources if r["status"] in ("SUCCESS","FAILED")]
    if len(sources) != 1:
        raise ValueError("Expected one completed baseline for " + entry["layout_id"])
    source, original = sources[0]
    held = original["held_root"]
    if held is None:
        raise ValueError("Paired assistance requires an actual qualified held root")
    meta = dict(entry, condition="gap_overhead", start_type="replayed_from_reset", tile_scale=1.,
                checkpoint=original["checkpoint"], critic_enabled=False, video_fps=20, display_rotate_180=True,
                motion_source="shared_pick_then_held_gap_preposition_then_unmodified_pi05")
    rec = open_attempt(root, "gap-overhead-"+entry["layout_id"], meta)
    if rec is None:
        return
    result = dict(meta, held_root=held, source_episode=source.name, success=False, conditional_success=False,
                  held_hover_steps=0, insertion_policy_steps=0, pick_handoff=original["pick_handoff"])
    env = mon = actor = spec = None
    status, error = "ERROR", None
    try:
        env, obs, mon, spec, start, proof = replay_query(source, held["decision"], on_frame=rec.frame)
        result["task_spec"] = spec
        result["replay"] = proof
        write(rec.pending/"matched_root.json", proof)
        assert held_state(mon)[0]
        def step(a, phase):
            nonlocal obs
            obs,_,_,_ = env.step(a.tolist())
            rec.frame(obs,a,phase,float(env.sim.data.time)-start,mon.summary(),env.get_sim_state())
        cal = camera_calibration(env)
        write(rec.pending/"calibration.json",cal)
        answer = current_session_point(obs,root/"inbox",rec.pending,question=GAP_QUESTION)
        cfg = ApproachConfig(**plan["approach"])
        gap = pixel_at_top(answer,cal,0.,cfg)
        write(rec.pending/"task_inputs.json",dict(
            location=dict(source="current_session_visual_point",role="target_gap_center",
                          pixel=answer,world_m=gap.tolist(),reference_plane="table_z"),
            subgoal=dict(source="registered",vlm_output=None),
            constraints=dict(source="registered",protected=entry["protected"],vlm_output=None)))
        servo = RobotApproach(env.robots[0],env.sim,gap,cfg)
        for action,phase in held_hover(servo,gap,plan["held_hover"]):
            step(action,phase)
            result["held_hover_steps"]+=1
        ready, detail = held_state(mon)
        result["held_at_second_handoff"] = detail
        if not ready:
            raise PointUnavailable("lost_qualified_grip_or_protection_while_hovering")
        obs=env.env._get_observations(force_update=True)
        result["insert_handoff"]=dict(time_s=float(env.sim.data.time)-start,frame_index=len(rec.frames)-1)
        actor=ActorClient(url)
        result["server"]=actor.metadata
        limit=plan["insertion_budget"]
        while result["insertion_policy_steps"]<limit:
            d=len(rec.decisions)
            seed=sample_seed(entry["seed"],held["decision"]+d)
            inp=prepare_observation(obs,PLACE)
            chunk,noise,duration=actor.infer(inp,seed)
            rec.decision(inp,chunk,noise=noise,seed=seed,sim_state=env.get_sim_state(),
                         sim_seconds=float(env.sim.data.time)-start,
                         metadata=dict(phase="overhead_insertion",candidate=0,prefix=plan["prefix"],inference_seconds=duration))
            for a in chunk[:min(plan["prefix"],limit-result["insertion_policy_steps"])]:
                step(a,"overhead_insertion")
                result["insertion_policy_steps"]+=1
                if mon.summary()["success"]:
                    result["success"]=True
                    break
            if result["success"]:
                break
        result["termination"]="stable_gap_insert" if result["success"] else "insertion_budget"
        status="SUCCESS" if result["success"] else "FAILED"
    except PointUnavailable as exc:
        result["termination"],status=str(exc),"FAILED"
    except Exception:
        error=traceback.format_exc()
    finally:
        if mon is not None:
            result["physical"]=mon.summary()
            z=mon.arrays()
            np.savez_compressed(rec.pending/"physical_trace.npz",**z)
            result["pickup"]=pickup_outcome(z,result["physical"],spec)
        result["conditional_success"]=result["success"]
        if actor is not None:
            actor.close()
        if env is not None:
            env.close()
        folder=rec.finalize(result,status,error)
    r=read_json(folder/"result.json")
    print(json.dumps(dict(episode=folder.name,status=r["status"],reason=result.get("termination"),errors=r["errors"])),flush=True)
    if r["status"]=="ERROR":
        raise RuntimeError("Technical failure: "+folder.name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("layouts",nargs="+")
    p.add_argument("--url",default="ws://host.docker.internal:8036")
    a=p.parse_args()
    plan=read_json(a.root/"protocol.json")
    entries={x["layout_id"]:x for x in plan["entries"]}
    for name in a.layouts:
        run(a.root,entries[name],plan,a.url)
