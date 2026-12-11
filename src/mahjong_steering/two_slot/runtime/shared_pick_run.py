"""From-reset comparison of an unassisted pick and two shared preposition conditions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from episode_record import EpisodeRecord
from gate_runner import setup
from grasp_xy import GraspCorridor
from pick_cue import CUE_CONDITIONS, apply_cue, copy_matched_point, store_handoff_view, verify_shared_handoff
from multiview_grasp import describe_camera_points, render_policy_marks, select_contact_pair
from pick_study import stage_instruction
from policy_io import ActorClient, CHECKPOINT, SETTLE_ACTION, prepare_observation, sample_seed
from shared_pick import (ApproachConfig, PointUnavailable, RobotApproach, camera_calibration,
                         current_session_point, pixel_at_top, to_robot_base)


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def pickup_outcome(trace, event, spec):
    t=trace["t"]-trace["t"][0]
    names=spec["object_names"]
    i=names.index("incoming")
    q=trace["quaternions"][:,i]
    rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    up=rot[:,2,:]
    hx,hy,hz=spec["criteria"]["tile_half_size_xyz_m"]
    supported=(up[:,2]>0)&(np.abs(hz*up[:,0])<=hx*up[:,2]+1e-9)&(np.abs(hz*up[:,1])<=hy*up[:,2]+1e-9)
    times=event["first_event_seconds"]
    grasp,lift,fall=(times.get(k) for k in ("grasped","lifted","fall:incoming"))
    def through(time):
        if time is None:
            return False
        return bool(supported[t<=time+1e-8].all() and (fall is None or fall>time))
    return dict(grasp_s=grasp,lift_s=lift,fall_s=fall,upright_through_grasp=through(grasp),
                upright_lift=through(lift),fell_before_grasp=grasp is not None and fall is not None and fall<=grasp,
                fell_then_lifted=lift is not None and grasp is not None and fall is not None and fall<=grasp,
                tilted_without_confirmed_fall_before_lift=lift is not None and not through(lift) and (fall is None or fall>lift),
                peak_tilt_before_grasp_deg=float(trace["tilt_deg"][t<=grasp+1e-8,i].max()) if grasp is not None else None,
                peak_tilt_through_lift_deg=float(trace["tilt_deg"][t<=lift+1e-8,i].max()) if lift is not None else None)


def run_one(root, entry, condition, protocol, url):
    parent=root/"episodes"
    stem="shared-{}-{}".format(condition,entry["layout_id"])
    old=sorted(parent.glob(stem+"-*/result.json"))
    if any(json.loads(p.read_text())["status"] in ("SUCCESS","FAILED") for p in old):
        return
    if list(parent.glob("."+stem+"-*.pending")):
        raise RuntimeError("Incomplete attempt is already present: "+stem)
    meta=dict(entry,condition=condition,tile_scale=1.,start_type="reset",critic_enabled=False,
              checkpoint=CHECKPOINT,video_fps=20,display_rotate_180=True,
              motion_source="pi05_libero" if condition=="B" else "open_gripper_preposition_then_pi05_libero")
    if condition=="vlm_xy":
        meta["motion_source"]="open_gripper_preposition_then_pi05_libero_with_horizontal_projection"
    recorder=EpisodeRecord(parent,stem+"-{:02d}".format(len(old)+1),meta)
    result=dict(meta,success=False,script_steps=0,policy_steps=0,settle_steps=0,handoff=None,
                outcome_type="infrastructure_error",active_steps=0,steps_within_budget=0)
    env=actor=monitor=None
    matched_source=None
    multiview=condition in ("vlm_both","vlm_contacts")
    guided=condition=="vlm_xy"
    corridor=None
    guidance_log=[]
    cue_active=condition in CUE_CONDITIONS or multiview
    status="ERROR"
    error=None
    try:
        np.random.seed(entry["seed"])
        env,obs,monitor,spec=setup(dict(entry,gate=2,tile_scale=1.))
        result["task_spec"]=spec
        if spec["criteria"]["tile_height_m"]!=.040 or spec["criteria"]["tile_mass_kg"]!=.035:
            raise ValueError("Unexpected tile geometry or mass")
        start=float(env.sim.data.time)
        def elapsed():
            return float(env.sim.data.time)-start
        def save_frame(action,phase):
            recorder.frame(obs,action,phase,elapsed(),monitor.summary(),env.get_sim_state())
        def step(action,phase):
            nonlocal obs
            obs,_,_,_=env.step(action.tolist())
            save_frame(action,phase)
        save_frame(None,"reset")
        for _ in range(protocol["settle_steps"]):
            step(SETTLE_ACTION,"dummy")
            result["settle_steps"]+=1
        cfg=ApproachConfig(**protocol["approach"])
        cal=camera_calibration(env)
        write(recorder.pending/"calibration.json",cal)
        if condition!="B":
            if (cue_active or guided or condition=="vlm_clean_match") and "point_source_batch" in protocol:
                matched_source,answer=copy_matched_point(root.parent/protocol["point_source_batch"],
                    entry["layout_id"],obs,recorder.pending,protocol.get("source_condition","vlm"))
                result["point_source_attempt"]=matched_source.name
                target=pixel_at_top(answer,cal,protocol["tile_height_m"],cfg)
                result["cued_decisions"]=[]
            elif condition=="vlm" or cue_active or guided:
                answer=current_session_point(obs,root/"inbox",recorder.pending)
                target=pixel_at_top(answer,cal,protocol["tile_height_m"],cfg)
                result["cued_decisions"]=[]
            else:
                body=monitor.bodies[spec["object_names"].index("incoming")]
                target=env.sim.data.body_xpos[body].copy()+env.sim.data.body_xmat[body].reshape(3,3)[:,2]*(protocol["tile_height_m"]/2.)
            result["point_top_world_m"]=target.tolist()
            result["point_top_base_m"]=to_robot_base(target,cal).tolist()
            servo=RobotApproach(env.robots[0],env.sim,target,cfg)
            for _ in range(cfg.max_steps):
                action=servo.command()
                if action is None:
                    break
                step(action,"open_"+servo.phase)
                result["script_steps"]+=1
            if not servo.ready:
                raise PointUnavailable("preposition_timeout")
            pad,gap=servo.pad_pose()
            result["handoff_pad_world_m"]=pad.tolist()
            result["handoff_pad_separation_mm"]=gap*1000
            result["estimated_hover_error_mm"]=float(np.linalg.norm(pad-servo.hover)*1000)
            if guided:
                corridor=GraspCorridor(servo,target,protocol["grasp_corridor"])
        # No policy action exists before this boundary. Force fresh sensors, then request a new chunk.
        obs=env.env._get_observations(force_update=True)
        if multiview:
            marks=select_contact_pair(env,obs,target,root/"affordance_inbox",recorder.pending) if condition=="vlm_contacts" else np.atleast_2d(target)
            result["mark_points_world_m"]=marks.tolist()
        result["handoff"]=dict(time_s=elapsed(),frame_index=len(recorder.frames)-1,
                               fresh_observations=True,queued_actions=0)
        write(recorder.pending/"handoff.json",result["handoff"])
        actor=ActorClient(url)
        result["server"]=actor.metadata
        decision=0
        phase="policy"
        for _ in range(0,protocol["policy_budget"]+protocol["post_steps"],protocol["prefix"]):
            physical=monitor.summary()
            prompt=stage_instruction("B",spec["language"],physical)
            policy_obs=prepare_observation(obs,prompt)
            if matched_source is not None and decision==0:
                verify_shared_handoff(matched_source,policy_obs,env.get_sim_state(),elapsed())
                result["exact_control_handoff_verified"]=True
            if cue_active and decision<protocol.get("cue_decision_limit",4):
                plain=policy_obs
                if multiview:
                    projections=describe_camera_points(env,marks)
                    policy_obs=render_policy_marks(plain,projections,condition=="vlm_contacts",protocol["prompts"][condition])
                    write(recorder.pending/("cue_projection_{:06d}.json".format(decision)),projections)
                else:
                    policy_obs=apply_cue(plain,condition,answer,protocol)
                result["cued_decisions"].append(decision)
                if decision==0:
                    store_handoff_view(recorder.pending,plain,policy_obs)
            seed=sample_seed(entry["seed"],decision)
            chunk,noise,duration=actor.infer(policy_obs,seed)
            recorder.decision(policy_obs,chunk,noise=noise,seed=seed,sim_state=env.get_sim_state(),sim_seconds=elapsed(),
                              metadata=dict(phase=phase,prefix=protocol["prefix"],inference_seconds=duration,candidate=0))
            for j,proposed in enumerate(chunk[:protocol["prefix"]]):
                action=proposed
                if guided:
                    pad,_=servo.pad_pose()
                    action,changed=corridor.action(proposed)
                    guidance_log.append(dict(decision=decision,offset=j,time_s=elapsed(),active=corridor.active,
                        changed=changed,pad_world_m=pad.tolist(),proposed=proposed.tolist(),applied=action.tolist()))
                first=result["policy_steps"]==0
                step(action,"pi05_takeover" if first else phase)
                if action[-1]>.5:
                    cue_active=False
                result["policy_steps"]+=1
                if result["policy_steps"]<=protocol["policy_budget"]:
                    result["physical"]=monitor.summary()
                    if result["physical"]["success"]:
                        result["success"]=True
                        break
                if result["policy_steps"]==protocol["policy_budget"]:
                    phase="post_budget_observation"
            if result["success"]:
                break
            decision+=1
        result["outcome_type"]="stable_placement" if result["success"] else "policy_budget"
        status="SUCCESS" if result["success"] else "FAILED"
    except PointUnavailable as exc:
        result["outcome_type"]=str(exc)
        status="FAILED"
    except Exception:
        error=traceback.format_exc()
    finally:
        if guided:
            write(recorder.pending/"horizontal_guidance.json",guidance_log)
            result["horizontally_changed_steps"]=corridor.changed if corridor is not None else 0
            result["horizontal_control"]="projection onto estimated top XY corridor; simulator object state excluded"
        result["active_steps"]=result["policy_steps"]
        result["steps_within_budget"]=min(result["policy_steps"],protocol["policy_budget"])
        if monitor is not None:
            result.setdefault("physical",monitor.summary())
            result["physical_after_observation"]=monitor.summary()
            trace=monitor.arrays()
            np.savez_compressed(recorder.pending/"physical_trace.npz",**trace)
            result["pickup"]=pickup_outcome(trace,result["physical"],spec)
        if actor is not None:
            try: actor.close()
            except Exception: pass
        if env is not None:
            env.close()
        result["termination"]=result["outcome_type"]
        folder=recorder.finalize(result,status,error)
    receipt=json.loads((folder/"result.json").read_text())
    print(json.dumps(dict(attempt=folder.name,status=receipt["status"],handoff=result["handoff"],
                          script_steps=result["script_steps"],policy_steps=result["policy_steps"],
                          pickup=result.get("pickup"),errors=receipt["errors"])),flush=True)
    if receipt["status"]=="ERROR":
        raise RuntimeError("Check archived error for "+folder.name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--condition",choices=("B","oracle","vlm","vlm_both","vlm_contacts","vlm_xy","vlm_clean_match")+CUE_CONDITIONS,required=True)
    p.add_argument("--layouts",nargs="+",required=True)
    p.add_argument("--url",default="ws://host.docker.internal:8036")
    args=p.parse_args()
    protocol=json.loads((args.root/"protocol.json").read_text())
    entries={e["layout_id"]:e for e in protocol["entries"]}
    for layout in args.layouts:
        run_one(args.root,entries[layout],args.condition,protocol,args.url)
