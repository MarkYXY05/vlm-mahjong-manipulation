"""Sample four frozen proposals at a reached state and measure paired physical consequences."""
import argparse
import json
from pathlib import Path
from time import monotonic

import imageio.v2 as imageio
import mujoco
import numpy as np

from gap_replay import read_json, replay_query
from native_gap_pilot import distance
from policy_io import ActorClient, prepare_observation, sample_seed
from replay_root import _memory, compare_tree


def signature(env, mon):
    """Physics, controller, sensors and event memory after exact action-prefix replay."""
    memory = _memory(env, mon)
    # replay_query has already compared every substep of the past physical trace.
    acc = mon.accumulator
    memory["monitor_state"] = dict(events=dict(acc.events), prior_samples=len(acc.records),
                                   side_starts=np.nan_to_num(acc.side_start,nan=-1.),
                                   grasp_start=acc.grasp_start, ever_fallen=acc.ever_fallen.copy(),
                                   action=mon.action.copy())
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    native = np.empty(mujoco.mj_stateSize(env.sim.model._model,state_type))
    mujoco.mj_getState(env.sim.model._model,env.sim.data._data,native,state_type)
    memory["integration"] = native
    return memory


def movie_frame(obs):
    keys=("agentview_image","robot0_eye_in_hand_image")
    return np.concatenate([obs[k][::-1,::-1] for k in keys],axis=1)


def run(root, entry, plan, url):
    out = root/"roots"/entry["id"]
    if (out/"complete.json").is_file():
        return
    out.mkdir(parents=True,exist_ok=True)
    ep = root.parent/entry["batch"]/"episodes"/entry["attempt"]
    source = read_json(ep/"result.json")["result"]
    query = read_json(ep/"decisions"/("{:06d}.json".format(entry["decision"])))
    first_noise_index = entry["decision"]
    if source["condition"]=="gap_overhead":
        first_noise_index += source["held_root"]["decision"]
    assert sample_seed(source["seed"],first_noise_index) == query["seed"]
    actor = ActorClient(url)
    reference = None
    try:
        for k in range(4):
            dest = out/("candidate_"+str(k))
            wall_start=monotonic()
            env,obs,mon,spec,_,proof = replay_query(ep,entry["decision"])
            try:
                snap=signature(env,mon)
                if reference is None:
                    reference=snap
                else:
                    same=compare_tree(reference,snap)
                    if not same["exact"]:
                        raise RuntimeError("Root memory differs: "+str(same["different_paths"][:5]))
                if mon.summary()["protected_fallen"]:
                    raise ValueError("A protected fall had occurred before the action")
                inp=prepare_observation(obs,query["policy_obs"]["prompt"])
                if k==0:
                    first_candidate = plan.get("first_candidate_index", 0)
                    seeds=np.array([sample_seed(source["seed"],first_noise_index,first_candidate+c) for c in range(4)],np.int64)
                    choices=[actor.infer(inp,int(s)) for s in seeds]
                    chunks=np.stack([x[0] for x in choices])
                    noise=np.stack([x[1] for x in choices])
                    reference_choice = (actor.infer(inp, query["seed"]) if first_candidate else choices[0])
                    with np.load(ep/"decisions"/("{:06d}.npz".format(entry["decision"]))) as original:
                        np.testing.assert_array_equal(original["action_chunk"],reference_choice[0])
                        np.testing.assert_array_equal(original["noise"],reference_choice[1])
                    inputs=dict(fixed_rgb=inp["observation/image"],wrist_rgb=inp["observation/wrist_image"],
                                robot_state=inp["observation/state"],instruction=np.asarray(inp["prompt"]),
                                protected=np.array(["left","right"]),actions=chunks[:,:plan["prefix"]])
                    prior=max(0,proof["frame"]-plan["prefix"])
                    history=[]
                    for frame in (prior,proof["frame"]):
                        with np.load(ep/"frames"/("{:06d}.npz".format(frame)),allow_pickle=False) as past:
                            history.append({k:past["obs/"+k].copy() for k in
                                            ("agentview_image","robot0_eye_in_hand_image","robot0_eef_pos",
                                             "robot0_eef_quat","robot0_gripper_qpos")})
                    inputs.update({"history_native_"+k:np.stack([h[k] for h in history]) for k in history[0]})
                    inputs["history_frame_indices"]=np.array([prior,proof["frame"]])
                    records={"critic_inputs.npz":inputs,"proposals.npz":dict(chunk=chunks,noise=noise,seeds=seeds)}
                    for name, fields in records.items():
                        if (out/name).exists():
                            with np.load(out/name,allow_pickle=False) as saved:
                                for key,value in fields.items():
                                    np.testing.assert_array_equal(saved[key],value)
                        else:
                            np.savez_compressed(out/name,**fields)
                    receipt=dict(entry,verification=proof,actor=actor.metadata)
                    if (out/"root.json").exists():
                        assert read_json(out/"root.json")==receipt
                    else:
                        (out/"root.json").write_text(json.dumps(receipt,indent=2)+"\n")
                if (dest/"result.json").is_file():
                    continue
                # Keep an interrupted branch under a separate attempt directory.
                if dest.exists():
                    j=1
                    while (out/(dest.name+"_incomplete_"+str(j))).exists():j+=1
                    dest.rename(out/(dest.name+"_incomplete_"+str(j)))
                dest.mkdir()
                actions=[]; proposed=[]; noises=[]; used_seeds=[]
                request_s=float(choices[k][2])
                start_t=mon.accumulator.records[-1]["t"]
                start_dist=distance(env,mon.spec)
                initial=mon.summary()
                with imageio.get_writer(str(dest/"review.mp4"),fps=20,codec="libx264",macro_block_size=1) as movie:
                    movie.append_data(movie_frame(obs))
                    for j in range(1+plan["continuation_chunks"]):
                        if j==0:
                            chunk,jn,js=chunks[k],noise[k],int(seeds[k])
                        else:
                            js=sample_seed(source["seed"],first_noise_index+j,0)
                            chunk,jn,seconds=actor.infer(prepare_observation(obs,inp["prompt"]),js)
                            request_s+=seconds
                        proposed.append(chunk);noises.append(jn);used_seeds.append(js)
                        for action in chunk[:plan["prefix"]]:
                            obs,_,_,_=env.step(action.tolist())
                            actions.append(action)
                            movie.append_data(movie_frame(obs))
                        if j==0:
                            prefix_gain=start_dist-distance(env,mon.spec)
                last=mon.summary()
                trace=mon.arrays(); mask=trace["t"]>=start_t-1e-9
                np.savez_compressed(dest/"physics.npz",**{key:value[mask] for key,value in trace.items()})
                np.savez_compressed(dest/"actions.npz",applied=actions,proposals=proposed,noise=noises,seeds=np.array(used_seeds,np.int64))
                data=dict(root=entry["id"],layout=entry["layout"],source=entry["source"],phase=entry["phase"],
                          candidate=k,steps=len(actions),progress_m=start_dist-distance(env,mon.spec),
                          prefix_progress_m=prefix_gain,new_stable=last["placed_stable"] and not initial["placed_stable"],
                          risk=bool(last["protected_fallen"]),protected_fallen=last["protected_fallen"],
                          stable_at_end=last["placed_stable"],complete_at_end=last["success"],
                          first_events=last["first_event_seconds"],matched_root_frames=proof["physics_control_frames"],
                          collector_wall_s=monotonic()-wall_start,policy_request_wall_s=request_s)
                (dest/"result.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
                print(entry["id"],k,round(data["progress_m"],4),data["protected_fallen"],flush=True)
            finally:
                env.close()
        records=[read_json(out/("candidate_"+str(k))/"result.json") for k in range(4)]
        (out/"complete.json").write_text(json.dumps(records,indent=2)+"\n")
    finally:
        actor.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("ids",nargs="+")
    p.add_argument("--url",default="ws://host.docker.internal:8036")
    args=p.parse_args()
    plan=read_json(args.root/"protocol.json")
    entries={r["id"]:r for r in read_json(args.root/"roots.json")}
    for name in args.ids:
        run(args.root,entries[name],plan,args.url)
