"""Register sources, interventions and independent evaluation geometries before any C outcome."""
import json, os, shutil
from pathlib import Path
import numpy as np
from scene import coordinates, FACES

O=Path(os.environ["PYC"]); B=Path(os.environ["FORMAL_B"])
load=lambda p:json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2)+"\n")
assert not (O/"protocol.json").exists()
families=load(B/"protocol.json")["families"]
by_case={e["family"]:e for e in families}
records=load(B/"compact/train.json")["records"]
rng=np.random.default_rng(670529)
seen=set(); candidates=[]
for row in records:
    e=by_case[row["episode_id"]]
    if e["task"]!="insert" or row["stage"] not in ("entry","semantic"):continue
    with np.load(B/"compact"/row["archive"]) as z:
        risk=z["violation"][:,1:].any(-1);mixed=bool(risk.any() and not risk.all())
    candidates.append((row,e,mixed,float(rng.random())))
# Expose many distinct independent states, including naturally all-safe near-boundary examples.
roots=[]
for stage in ("semantic","entry"):
    for want,n in ((True,12),(False,4)):
        count=0
        for row,e,mixed,_ in sorted(candidates,key=lambda x:x[3]):
            if row["stage"]!=stage or mixed!=want or e["family_id"] in seen:continue
            roots.append(dict(episode=e["family"],root=row["root_id"],stage=stage,family=e["family_id"],natural_mixed=mixed))
            seen.add(e["family_id"]);count+=1
            if count==n:break
# Fit the fixed predictor on one original observation per B training geometry per role.
points={r:{} for r in ("incoming","target")}
for e in families:
    f=B/"families"/e["family"]/"source.json"
    if e["split"]!="train" or not f.exists():continue
    p=load(f)["points"]
    for role in points:
        a=p.get(role,{}).get("answer",{})
        if a.get("visible"):points[role].setdefault(e["family_id"],[a["u"],a["v"]])
prior={k:dict(zip(("u","v"),map(int,np.rint(np.median(list(v.values()),axis=0))))) for k,v in points.items()}
save(O/"fixed_prior.json",{"source":"median current-camera point per B training family","counts":{k:len(v) for k,v in points.items()},"pixels":prior})
tasks=[];eval_set=[]
for i in range(16):
    family=f"C{i+1:03}";task="beside" if i%4==3 else "insert"
    target=rng.uniform([-.04,.068],[.078,.157]).tolist()
    incoming=rng.uniform([-.142,-.187],[-.038,-.102]).tolist()
    amount=[0,2,6][i%3]; zone="none" if not amount else ("near" if i%2 else "far")
    e=dict(family_id=family,seed=963100+i*83,incoming_xy=incoming,target_xy=target,row_yaw_rad=float(rng.uniform(-.34,.34)),
           tile_yaw_rad=float(rng.uniform(-.23,.23)),gap_mm=[50,52,66,80][(i+i//4)%4],task=task,split="validation",
           background_count=amount,background_zone=zone,faces=list(rng.choice(FACES,3+amount)),background_xy=[],
           row_offset_m=.075 if task=="beside" else 0.,prompt=next(v["prompt"] for v in families if v["task"]==task),
           windows=["entry","semantic"],long_windows=[])
    for j in range(amount):
        for _ in range(20000):
            pt=rng.uniform([-.205,-.025],[.22,.245]);dist=np.linalg.norm(pt-target)
            if (zone=="near" and not .065<dist<.17) or (zone=="far" and dist<.14):continue
            if min(np.linalg.norm(pt-v) for v in map(np.asarray,coordinates(e).values()))<.051:continue
            e["background_xy"].append(pt.tolist());break
        else:raise RuntimeError("scene registration")
    for loc in ("vision","prior"):
        for cue in ("vision","fixed"):
            case=dict(e,family=family+"-"+loc+"-"+cue,loc=loc,cue=cue);tasks.append(case)
            if loc==cue=="vision":eval_set.append(case["family"])
assert not {tuple(e["incoming_xy"]) for e in tasks} & {tuple(e["incoming_xy"]) for e in families}
save(O/"protocol.json",dict(seed=670529,families=tasks,natural_eval_cases=eval_set,controlled_train_roots=roots,
   fixed_cue="Open your fingers and lift the hand straight upward, leaving the tile in place.",
   primary="Real two-second fall vs no fall, same new-stable flag, absolute progress difference at most 0.002 m. Both-useful counted separately.",
   arms="Same initial geometry, reset seed and per-query flow seed across four localization x cue arms. Both pickup and target use each assigned localization. Only vision/vision produces held-out natural K4.",
   models="Use the original 3M 48 epoch budget, AdamW, ordering, normalization, training and development groups, original epoch selection. For augmented training alternate controlled and natural K4 at eligible training roots. All new C families reserved for evaluation. No C selection or fitting.",
   actions="Same natural parent c0; four symmetric 5-step bounded proposal perturbations in Y and wrist yaw, or Z and wrist roll. Natural continuations with original seeds, guidance and observer. All selected B roots/attempts included in counts.",
   limits="All registered 16 families and four arms; evaluate entry and postsemantic if reached before success with full-prefix K4 and usable visual roles; all missing or censored denominators recorded."))
a=O/"controlled"
for sub in ("families","scenes","locks"): (a/sub).mkdir(exist_ok=True)
for name in ("assets","inbox"):(a/name).symlink_to(O/name,target_is_directory=True)
(a/"guide.json").symlink_to(O/"guide.json")
for t in roots:
    case=t["episode"];stage=t["stage"];base=B/"families"/case;dst=a/"families"/case
    dst.mkdir(exist_ok=True);g=dst/stage;g.mkdir()
    for name in ("source.json","source_controls.npz"):(dst/name).symlink_to(base/name)
    for name in ("observation.npz","root.json"):(g/name).symlink_to(base/stage/name)
    with np.load(base/stage/"proposals.npz") as z:
        chunks=np.repeat(z["chunks"][:1],4,axis=0);orig=chunks[0].copy()
        delta=np.array([[0,.10,0,0,0,.12,0],[0,-.10,0,0,0,-.12,0],[0,0,.11,.12,0,0,0],[0,0,-.11,-.12,0,0,0]])
        for k in range(4):chunks[k,:5]=np.clip(orig[:5]+delta[k],-1,1)
        np.savez_compressed(g/"proposals.npz",chunks=chunks,seeds=np.repeat(z["seeds"][0],4),noise=np.repeat(z["noise"][:1],4,axis=0))
    save(g/"intervention.json",dict(root=t,source_kind="controlled_perturbation",parent_candidate=0,first_steps=5,delta=delta.tolist(),clip=[-1,1]))
save(a/"protocol.json",{"families":[dict(by_case[t["episode"]],long_windows=[]) for t in roots]})
print("registered",len(roots),"controlled roots;",len(tasks),"full episodes;",len(eval_set),"fresh layouts")
