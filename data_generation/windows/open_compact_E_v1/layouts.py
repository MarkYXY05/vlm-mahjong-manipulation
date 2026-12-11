"""Register new geometries and their family-level split before formal collection."""
import json, math, os
from pathlib import Path
import numpy as np
from scene import FACES
P=Path(os.environ["ROW_E"])
OPEN="Slide the two standing neighbor tiles apart to make enough space for an upright mahjong tile in the center."
CLOSE="Gently slide the two outer tiles inward to close the gaps around the newly inserted upright center tile."
def layout(name,seed,bg=0,gap=24):
    rng=np.random.default_rng(seed)
    target=rng.uniform([-.035,.064],[.055,.125])
    entry=dict(family=name,family_id=name,task="open_insert_compact",seed=seed,gap_mm=gap,background_count=bg,
        row_offset_m=0.,incoming_xy=rng.uniform([-.135,-.17],[-.07,-.115]).tolist(),target_xy=target.tolist(),
        row_yaw_rad=float(rng.uniform(-.15,.15)),tile_yaw_rad=float(rng.uniform(-.12,.12)),
        faces=rng.choice(FACES,3+bg).tolist(),background_xy=[],prompt=OPEN+" Then insert the loose tile and close the row.")
    for _ in range(bg):
        for i in range(1000):
            v=rng.uniform([-.22,-.05],[.22,.24])
            if np.linalg.norm(v-target)<.115 or np.linalg.norm(v-entry["incoming_xy"])<.10:continue
            if all(np.linalg.norm(v-a)>.063 for a in entry["background_xy"]):
                entry["background_xy"].append(v.tolist());break
        else:raise ValueError(name)
    return entry
def register():
    dest=P/"protocol.json"
    if dest.exists():raise FileExistsError(dest)
    rng=np.random.default_rng(291129);families=[]
    for block in range(2):
        order=rng.permutation(20)
        for j in range(20):
            i=block*20+j
            split="train" if order[j]<14 else ("validation" if order[j]<17 else "test")
            e=layout(f"E{i+1:03d}", 9201731+131*i,[0,2,4][j%3],[22,25,28][(j//3+block)%3])
            e.update(split=split);families.append(e)
    dest.write_text(json.dumps(dict(families=families,prompts=dict(open=OPEN,close=CLOSE),
        partition="40 new independent paired layouts. 28/6/6 train/validation/test; keep all phases, generators and candidate siblings of one family together. Pilot layouts are outside these partitions.",
        source="Scripted contact manipulation and physical pick/transport/release for preparing stage starts; archive complete control stream and native dual-camera video. Close needs a previously reached stable unheld insertion and a noncompact row. Source failures retained.",
        candidates="Each reached root gets a frozen pi05 natural K4 with first five proposed actions, common seeded continuation, and a separately identified controlled K4 with logged contact-teacher prefixes and shared scripted continuation. Horizon 40 native control steps. No mixing between generators in evaluation.",
        supervision="Progress in meters towards usable slot for open; excess adjacent spacing for close. Keep signed two-second error reduction, endpoint/dwell, latched object falls and upright support. Current critic is not retrained; isolate the new label version.",
        test_policy="Reserve the test layouts for final evaluation. Automated quality checks and counts only; no model selection or manual tuning on these layouts."),indent=2)+"\n")
if __name__=="__main__":register()
