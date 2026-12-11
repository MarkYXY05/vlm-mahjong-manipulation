"""Small native LIBERO insertion pilot from reproducible, physically held starts."""
import argparse
import csv
import filecmp
import shutil
import subprocess
import sys
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from physical_events import PhysicalEventMonitor
from policy_io import ActorClient, CHECKPOINT, prepare_observation, sample_seed
from task_native import make_native_task


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def held_root(cfg, arrays, name, folder):
    steps = cfg["roots"][name]
    np.random.seed(cfg["seed"])
    env, spec = make_native_task(cfg["task"], cfg["seed"], cfg["layout"])
    try:
        obs = env.reset()
        for action in arrays["commands"][:steps]:
            obs, _, _, _ = env.step(action.tolist())
        mon = env.physical_monitor
        assert isinstance(mon, PhysicalEventMonitor)
        r = mon.accumulator.records[-1]
        ph = mon.summary()
        idx = list(arrays["steps"]).index(steps)
        err = np.linalg.norm(r["positions"] - arrays["xyz"][idx], axis=1).max()
        dots = np.abs((r["quaternions"] * arrays["rotation"][idx]).sum(axis=1))
        angle = np.rad2deg(2*np.arccos(np.clip(dots, 0, 1))).max()
        clearance = r["bottom_z"][0] - r["table_z"]
        if list(spec.protected_names) != ["left", "right"] or spec.criteria["tile_height_m"] != .04:
            raise ValueError("Expected original-size three-tile scene")
        if (err > .001 or angle > 1 or not ph["lifted"] or not r["pad_contacts"][0].all()
                or clearance < .010 or ph["protected_fallen"] or ph["incoming_fallen"] or r["tilt_deg"][0] > 5):
            raise ValueError(f"Disqualified root {name}: xyz error {err}, angle error {angle}, clearance {clearance}, events {ph}")
        inputs = prepare_observation(obs, cfg["prompt"])
        ctrl = env.robots[0].controller
        signature = dict(physics=env.get_sim_state(), goal_pos=ctrl.goal_pos, goal_ori=ctrl.goal_ori,
                         gripper=env.robots[0].gripper.current_action, contacts=r["pad_contacts"],
                         **{k:v for k,v in inputs.items() if k!="prompt"})
        root_file = folder/"root_observation.npz"
        if root_file.exists():
            with np.load(root_file, allow_pickle=False) as saved:
                for k,v in signature.items():
                    np.testing.assert_array_equal(saved[k], v, err_msg=f"{name}: {k}")
            expected = json.loads((folder/"root.json").read_text())
            if expected["events"] != ph["first_event_seconds"]:
                raise ValueError("Replayed event history differs")
        else:
            np.savez_compressed(root_file, **signature)
            save_json(folder/"root.json", dict(name=name, steps=steps, origin=cfg["source"],
                prompt=cfg["prompt"], objects=spec.object_names, protected=spec.protected_names,
                max_xyz_error_mm=1000*err,max_angle_error_deg=angle, clearance_mm=1000*clearance,
                events=ph["first_event_seconds"]))
        yield env, spec, obs
    finally:
        env.close()


def distance(env, spec):
    r = env.physical_monitor.accumulator.records[-1]
    goal = np.r_[spec.target_xy, r["table_z"] + spec.criteria["tile_height_m"]/2]
    return float(np.linalg.norm(r["positions"][0] - goal))


def rollout(env, spec, obs, cfg, name, actor, candidate, direct, folder):
    import imageio.v2 as imageio
    if (folder/"result.json").exists():
        return
    folder.mkdir(exist_ok=False)
    n = cfg["execute_steps"]
    count = cfg["direct_chunks"] if direct else 1 + cfg["continuation_chunks"]
    start_dist = distance(env,spec)
    controls, predictions, seeds = [], [], []
    def frame(observation):
        return np.concatenate([observation[k][::-1,::-1] for k in ("agentview_image","robot0_eye_in_hand_image")],axis=1)
    with imageio.get_writer(str(folder/"review.mp4"),fps=20,codec="libx264",macro_block_size=1) as movie:
        movie.append_data(frame(obs))
        for j in range(count):
            seed = sample_seed(cfg["seed"], cfg["roots"][name]+j, candidate if j==0 else 0)
            chunk, _, _ = actor.infer(prepare_observation(obs,cfg["prompt"]), seed)
            predictions.append(chunk)
            seeds.append(seed)
            for a in chunk[:n]:
                obs, _, _, _ = env.step(a.tolist())
                controls.append(a)
                movie.append_data(frame(obs))
            if j==0:
                first_progress = start_dist-distance(env,spec)
            if direct and env.physical_monitor.summary()["success"]:
                break
    ph = env.physical_monitor.summary()
    np.savez_compressed(folder/"actions.npz", proposals=predictions, applied=controls, seeds=np.array(seeds,np.int64))
    save_json(folder/"result.json", dict(root=name, candidate=candidate, mode="direct" if direct else "branch",
        checkpoint=CHECKPOINT, actor=actor.metadata, origin=cfg["source"], prefix_progress_m=first_progress,
        progress_m=start_dist-distance(env,spec), newly_fallen=ph["protected_fallen"], risk=int(bool(ph["protected_fallen"])),
        stable_insert=ph["stable_insert"], success=ph["success"], physical=ph, steps=len(controls),
        observation="../root_observation.npz", actions="actions.npz", video="review.mp4"))


def summary(out,cfg):
    rows=[]
    for f in sorted(out.glob("*/*/result.json")):
        r=json.loads(f.read_text())
        rows.append(dict(root=r["root"], mode=r["mode"], candidate=r["candidate"], progress_m=r["progress_m"],
                         risk=r["risk"], left=int("left" in r["newly_fallen"]),right=int("right" in r["newly_fallen"]),
                         success=r["success"],steps=r["steps"], video=str(f.parent.relative_to(out)/"review.mp4")))
    if not rows:
        raise ValueError("No finalized outcomes to summarize")
    with (out/"attempts.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/"critic_samples.jsonl").open("w") as stream:
        for row in rows:
            if row["mode"] != "branch":
                continue
            base=Path(row["video"]).parent
            example=dict(layout=cfg["layout"]["layout_id"], root=row["root"], candidate=row["candidate"],
                input=str(base.parent/"root_observation.npz"), input_keys=["observation/image","observation/wrist_image","observation/state"],
                instruction=cfg["prompt"], protected=cfg["protected"], action_file=str(base/"actions.npz"),
                candidate_key="proposals[0, :5]", label_horizon_steps=row["steps"], progress_m=row["progress_m"],
                left_fallen=row["left"], right_fallen=row["right"], any_protected_fallen=row["risk"],
                origin=cfg["source"], result=str(base/"result.json"))
            stream.write(json.dumps(example)+"\n")
    links=["# Three-tile insertion recordings", "", "The script prepares each starting state. Recording starts at policy handoff.", ""]
    for row in rows:
        links.append(f'- [{row["root"]} · {row["mode"]} · {row["candidate"]}]({row["video"]})'
                     f' · Success {row["success"]} · Neighbor fall {row["risk"]} · {row["steps"]} steps')
    (out/"RECORDINGS_ZH.md").write_text("\n".join(links)+"\n",encoding="utf8")
    coverage={}
    for name in cfg["roots"]:
        group=[r for r in rows if r["mode"]=="branch" and r["root"]==name]
        if len(group)==cfg["k"]:
            coverage[name]=dict(advancing=any(r["progress_m"]>0 for r in group), mixed=len({r["risk"] for r in group})==2,
                similar_progress_different_risk=any(a["risk"]!=b["risk"] and abs(a["progress_m"]-b["progress_m"])<=cfg["similar_progress_m"]
                                                   for a in group for b in group))
    save_json(out/"coverage.json",dict(layouts=1,completed_root_groups=len(coverage),roots=coverage))
    print(json.dumps(coverage,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("roots","direct","branches","summary"))
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--url",default="ws://127.0.0.1:8036")
    p.add_argument("--root",choices=["after_lift","gap_approach","pre_release"])
    p.add_argument("--candidate",type=int,choices=range(4),help="Run one worker (otherwise run the registered set serially)")
    a=p.parse_args()
    cfg=json.loads((a.inputs/"protocol.json").read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    for filename in ("protocol.json","prefix.npz"):
        original=a.inputs/filename
        registered=a.out/filename
        if registered.is_file():
            if not filecmp.cmp(original,registered,shallow=False):
                raise ValueError(f"Registered {filename} differs; use a separate output directory")
        else:
            shutil.copyfile(original,registered)
    if a.mode=="summary":
        return summary(a.out,cfg)
    if a.candidate is None:
        names = [a.root] if a.root else (["after_lift"] if a.mode=="direct" else cfg["roots"])
        for name in names:
            for candidate in range(cfg["k"] if a.mode=="branches" else 1):
                subprocess.run([sys.executable, str(Path(__file__).resolve()), a.mode,
                    "--inputs",str(a.inputs),"--out",str(a.out),"--url",a.url,
                    "--root",name,"--candidate",str(candidate)], check=True)
        return
    if not a.root or (a.mode!="branches" and a.candidate!=0):
        p.error("A single worker needs its root; only branches use indices above zero")
    actor=None
    try:
        if a.mode!="roots":
            actor=ActorClient(a.url)
            if actor.metadata.get("checkpoint")!=CHECKPOINT or actor.metadata.get("backend")!="gpu":
                raise ValueError("Require frozen pi05_libero GPU actor")
        with np.load(a.inputs/"prefix.npz",allow_pickle=False) as arrays:
            name, k = a.root, a.candidate
            folder=a.out/name
            folder.mkdir(exist_ok=True)
            dest=folder/("direct" if a.mode=="direct" else f"branch_{k}")
            if a.mode!="roots" and (dest/"result.json").exists():
                return
            with held_root(cfg,arrays,name,folder) as (env,spec,obs):
                if a.mode=="roots":
                    print(name,"qualified",flush=True)
                else:
                    rollout(env,spec,obs,cfg,name,actor,k,a.mode=="direct",dest)
    finally:
        if actor is not None:
            actor.close()


if __name__=="__main__":
    main()
