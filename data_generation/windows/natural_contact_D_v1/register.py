"""Lock independent new layouts, windows, data use and model comparisons before collection."""
import json, os
from pathlib import Path
import numpy as np
from scene import FACES,coordinates
d=Path(os.environ["NEW_D"]);b=Path(os.environ["FORMAL_B"]);c=Path(os.environ["PREV_C"])
assert not (d/"protocol.json").exists()
old=json.loads((b/"protocol.json").read_text())["families"]+json.loads((c/"protocol.json").read_text())["families"]
rng=np.random.default_rng(2026112904);entries=[]
for i in range(72):
    split="train" if i<48 else "validation";item=i%24
    name=f"D{i+1:03d}";task="beside" if item%6==5 else "insert"
    width=[50,52,56,66,80,52][(item//4+item%4)%6]
    bg=(0,2,6)[(item+item//6)%3];zone="none" if bg==0 else ("near" if item%4<3 else "far")
    target=rng.uniform([-.038,.068],[.080,.157]).tolist()
    e=dict(family_id=name,family=name,split=split,seed=7441000+i*127,task=task,
        prompt=next(s["prompt"] for s in old if s["task"]==task),gap_mm=width,background_count=bg,background_zone=zone,
        incoming_xy=rng.uniform([-.140,-.185],[-.040,-.105]).tolist(),target_xy=target,
        row_yaw_rad=float(rng.uniform(-.36,.36)),tile_yaw_rad=float(rng.uniform(-.24,.24)),
        row_offset_m=.075 if task=="beside" else 0.,faces=list(rng.choice(FACES,3+bg)),background_xy=[],
        windows=["entry","semantic","contact"],long_windows=[])
    for _ in range(bg):
        for attempt in range(4000):
            pt=rng.uniform([-.205,-.025],[.22,.245]);dist=np.linalg.norm(pt-target)
            if (zone=="near" and not .062<dist<.16) or (zone=="far" and dist<.14):continue
            if min(np.linalg.norm(pt-v) for v in map(np.asarray,coordinates(e).values()))<.051:continue
            e["background_xy"].append(pt.tolist());break
        else:raise RuntimeError(name)
    entries.append(e)
assert len(set(tuple(e["incoming_xy"]) for e in entries+old))-len(set(tuple(e["incoming_xy"]) for e in old))==72
assert len({e["seed"] for e in entries})==72 and not {e["seed"] for e in entries}&{e["seed"] for e in old}
protocol=dict(families=entries,seed=2026112904,base="69867c83",windows={
    "entry":"formal B footprint approach, bottom within 52 mm",
    "semantic":"first live observer instruction after measured opening",
    "contact":"first distinct natural replan after pickup with incoming bottom <=60 mm, intact protection and contact in previous 0.10 s between neighbor and incoming/robot, or a protected tilt >=3 degrees; pre-outcome only. Priority contact then entry then semantic if coincident; no duplicated states."},
    selection="One source per family. Include all attempts, abstentions, non-reached or terminal windows, short first chunks, and failed visual roles. Do not sample replacements by outcome. Native actor and VLM frontend, four natural seeds and two seconds.",
    matching="Same root, fully consumed first five and 40 observed steps, distinct applied prefix, progress difference <=2 mm, same new_stable, opposite any new protected fall. Report also both-useful: progress >=5mm or new_stable.",
    fit="3M original joint critic; B+D training, B validation selects epoch. Per epoch at most 319 randomly permuted roots; 48 epochs, 3840 updates and original configuration. Arms natural only; natural plus previous C controlled on alternate visits at enrolled B roots; same mixed data plus root-wise pairwise risk ranking for qualifying <=2mm safe/unsafe pairs. Same initialization and root ordering. Auxiliary weight 0.001, logistic over difference of any-fall log odds. C and D evaluation families never enter fitting. No tuning on new D validation.",
    evaluation="Freeze selectors (progress and progress-0.020*q_any) and compare all three arms, previous B natural and B+C controlled, first natural and hindsight. Primary fixed new D evaluation subset, C previous development results separate.",
    provenance="Physical truth for selection of collection windows and auditing only. Source points and semantic instruction are live multimodal RGB observations; no observer receives simulator coordinates. No controlled candidates collected in D.")
(d/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
(d/"logs/sources.queue").write_text("".join(e["family"]+"\n" for e in entries))
print(len(entries))
