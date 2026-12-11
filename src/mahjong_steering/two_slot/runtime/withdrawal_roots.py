"""Make small, replayable decision records from the first VLM instruction on each source table."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from gap_replay import read_json, replay_query
from gate_runner import setup
from policy_io import prepare_observation, sample_seed


FAMILIES = ("pair01", "pair02", "pair06", "pair08")
SOURCE = "stage2_vlm_instruction_vm_v1"
PACKETS = "stage2_vlm_withdraw_roots_v1"
BATCH = "stage3a_vlm_withdraw_vm_v1"
CAMERA_STATE = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
                "robot0_eef_quat", "robot0_gripper_qpos")


def put_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def root_info(base, family):
    ep = base / SOURCE / "episodes" / family
    r = read_json(ep / "result.json")
    cue = read_json(ep / "instruction.json")
    if not r["vlm_used"] or cue["phase"] != "withdraw":
        raise ValueError(f"{family} did not reach the recorded withdrawal instruction")
    for f in sorted((ep / "queries").glob("*.npz")):
        with np.load(f, allow_pickle=False) as q:
            if int(q["at_policy_step"]) == r["vlm_step"] and str(q["prompt"]) == r["semantic"]["prompt"]:
                decision = r["pick_and_hover"]["held"]["decision"] + int(f.stem)
                assert sample_seed(r["seed"], decision) == int(q["seed"])
                frame = round(r["vlm_time_s"] * 20)
                assert abs(frame / 20 - r["vlm_time_s"]) < 1e-7
                return dict(id=family+"-withdraw", layout=family, batch=PACKETS, attempt=family,
                            source=SOURCE, phase="withdraw", decision=decision, t_s=r["vlm_time_s"],
                            frame=frame, source_query=f.name)
    raise ValueError(f"No fresh actor query at the language switch in {family}")


def register(base):
    root=base / BATCH
    root.mkdir(parents=True, exist_ok=True)
    entries=[root_info(base, f) for f in FAMILIES]
    if (root/"protocol.json").exists():
        assert read_json(root/"roots.json") == entries
        return
    plan=dict(registered_utc=datetime.now(timezone.utc).isoformat(), families=FAMILIES, source=SOURCE,
              selection="First actual VLM withdrawal instruction, before the next sampled action. "
                        "Four existing Windows development families in their published order, regardless of outcome.",
              k=4,first_candidate_index=1,prefix=5,continuation_chunks=7,steps=40,
              progress_m=.005, similar_m=.002, frequency_hz=20,
              policy="Raw seven-dimensional frozen pi05_libero after the visual instruction. "
                     "Replay the archived source proposal as an identity check, collect independent noise indices 1-4. "
                     "Continuation noise is shared across candidates. Continue through first success to the full 2 s.",
              labels="Primary risk: new physical fall of left or right protected neighbor. Progress: distance gain in m "
                     "and newly stable insertion. Re-lift and post-release contact are auxiliary diagnostics.",
              split="Development only. All four candidates and all prior derivatives of each family stay together.",
              approval="Stage 3a only. No bulk collection, fitting or blind evaluation.")
    put_json(root/"roots.json", entries)
    put_json(root/"protocol.json", plan)


def prepare(base, family):
    root = base / BATCH
    e = next(v for v in read_json(root/"roots.json") if v["layout"]==family)
    ep = base / SOURCE / "episodes" / family
    src = read_json(ep / "result.json")
    original_result = read_json(base/src["source_batch"]/"episodes"/src["source_episode"]/"result.json")["result"]
    dest = base / PACKETS / "episodes" / family
    if (dest/"result.json").exists():
        return
    (dest/"frames").mkdir(parents=True, exist_ok=True)
    (dest/"decisions").mkdir(exist_ok=True)
    goal = src["semantic"]["prompt"]
    frame=e["frame"]
    fresh_at = {original_result[k]["frame_index"] for k in ("pick_handoff","insert_handoff")}
    entry = dict(gate=3, layout=src["task_spec"]["layout"], layout_id=family, seed=src["seed"],
                 condition="gap_vlm_withdraw", tile_scale=1.0, task_spec=src["task_spec"],
                 pick_handoff=original_result["pick_handoff"], insert_handoff=original_result["insert_handoff"])
    with np.load(ep/"full_trajectory.npz") as z:
        times=z["elapsed_s"][:frame+1]; commands=z["applied"][:frame+1]; states=z["sim_state"][:frame+1]
    np.random.seed(entry["seed"])
    env,obs,mon,spec=setup(entry)
    try:
        assert list(spec["object_names"]) == src["task_spec"]["object_names"]
        for n in range(frame+1):
            if n:
                obs,_,_,_=env.step(commands[n].tolist())
            np.testing.assert_array_equal(env.get_sim_state(), states[n])
            if n in fresh_at:
                obs=env.env._get_observations(force_update=True)
            if n in (frame-5,frame):
                np.savez_compressed(dest/"frames"/f"{n:06d}.npz",**{"obs/"+k:obs[k] for k in CAMERA_STATE})
        physical=mon.arrays()
        with np.load(ep/"physics.npz") as old:
            for k,v in physical.items():
                np.testing.assert_array_equal(v,old[k][:len(v)])
        if mon.summary()["protected_fallen"]:
            raise ValueError("Source root already violates neighbor protection")
        obs_in=prepare_observation(obs,goal)
        qdir=dest/"decisions"/f"{e['decision']:06d}"
        with np.load(ep/"queries"/e["source_query"]) as q:
            bundle={}
            for src_key,dst_key in (("fixed_rgb","observation/image"),("wrist_rgb","observation/wrist_image"),("state","observation/state")):
                np.testing.assert_array_equal(q[src_key],obs_in[dst_key])
                bundle["policy_obs/"+dst_key]=obs_in[dst_key]
            np.savez_compressed(qdir.with_suffix(".npz"),**bundle,sim_state=states[-1],action_chunk=q["raw_chunk"],noise=q["noise"])
            put_json(qdir.with_suffix(".json"),dict(frame_index=frame,policy_obs=dict(prompt=goal),seed=int(q["seed"])))
        np.savez_compressed(dest/"physical_trace.npz",**physical)
        np.savez_compressed(dest/"trajectory.npz",actions=commands,sim_state=states,sim_seconds=times,
                            phase=np.full(len(times),"source_replay"))
        put_json(dest/"source.json",dict(episode=family,batch=SOURCE,query=e["source_query"],
                                         cue=read_json(ep/"instruction.json"),checked_control_frames=len(times),
                                         checked_physics_samples=len(physical["t"]),source_ended_at_root=False))
        # This is the receipt of the original source trial. The packed trajectory ends just before its withdrawal.
        put_json(dest/"result.json",dict(status=src["status"],result=entry))
        print(f"{family}: verified {len(times)} control frames, {len(physical['t'])} physics samples and both policy cameras",flush=True)
    finally:
        env.close()


def verify(base, family):
    entry=next(r for r in read_json(base/BATCH/"roots.json") if r["layout"]==family)
    folder=base/entry["batch"]/"episodes"/entry["attempt"]
    env,_,monitor,_,_,proof=replay_query(folder,entry["decision"])
    try:
        assert not monitor.summary()["protected_fallen"]
        assert abs(proof["elapsed_s"]-entry["t_s"])<1e-7
        print(json.dumps(dict(family=family,**proof)),flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base",type=Path)
    ap.add_argument("command",choices=("register","prepare","verify"))
    ap.add_argument("families",nargs="*")
    args=ap.parse_args()
    if args.command=="register":
        register(args.base)
    else:
        for family in args.families or FAMILIES:
            if args.command=="verify":
                verify(args.base,family)
            else:
                prepare(args.base,family)
