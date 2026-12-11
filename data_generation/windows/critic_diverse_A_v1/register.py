import itertools,json,sys
from pathlib import Path
import numpy as np
from scene import build_assets,FACES,coordinates
from withdrawal_roots import put_json
p=Path(sys.argv[1]);assert not (p/'protocol.json').exists()
rng=np.random.default_rng(67582911);entries=[]
for i in range(24):
    bg=[0,2,6][i%3];g=[52,66,80][(i//3+i%3)%3];task='beside' if (i//3+i%3)%4==3 else 'insert'
    yaw=float(rng.uniform(-.32,.32));target=rng.uniform([-.035,.075],[.075,.155])
    incoming=rng.uniform([-.14,-.205],[-.045,-.125]);near=bool((i//3)%2);faces=list(rng.choice(FACES,3+bg));seed=291100+i
    e=dict(family=f'A{i+1:02d}',seed=seed,task=task,background_count=bg,background_zone='none' if not bg else ('near' if near else 'far'),
        target_xy=target.tolist(),incoming_xy=incoming.tolist(),row_yaw_rad=yaw,tile_yaw_rad=float(rng.uniform(-.18,.18)),gap_mm=g,row_offset_m=.075 if task=='beside' else 0.,
        faces=faces,background_xy=[],long_window='hover' if i in (0,1,2,12,13,14) else ('entry' if i in (6,7,8,18,19,20) else None),
        prompt=('Place the held mahjong tile upright in the gap between the two standing tiles.' if task=='insert' else 'Place the held mahjong tile upright on the blue spot beside the row of standing tiles.'))
    for j in range(bg):
        for attempt in range(20000):
            pt=rng.uniform([-.205,-.015],[.22,.245]);d=float(np.linalg.norm(pt-target))
            if (near and (d<.065 or d>.17)) or (not near and d<.135):continue
            if min(np.linalg.norm(pt-np.asarray(v)) for v in coordinates(e).values())<.050:continue
            e['background_xy'].append(pt.tolist());break
        else:raise ValueError(e)
    entries.append(e)
build_assets(p/'assets');put_json(p/'protocol.json',dict(families=entries,k=4,development=True,actor='pi05_libero',seed=67582911,
 acquisition='24 independent randomized geometries. Held-hover and first natural native query at slot/marker entrance (incoming bottom <= neighbor top + 12 mm, at most 100 steps; before any protected fall). First root requires a qualified lifted tile. No hindsight replacement.',
 motor='Visual point pickup and closed-loop XY grasp corridor, visual target held-hover, then raw frozen actor, no XY projection or semantic switching after hover. Natural branches execute all five proposed actions; later seeds paired by query ordinal. Distinct from prior measured-opening and VLM withdrawal policy.',
 labels='0.25 and 2 seconds, plus 6 and 14 seconds for 12 prospectively designated groups when reached. Per-object support duration 120 ms; two-second useful >=5 mm or new stable. Unobserved horizons missing.',
 commit_source='60dd2502c3c81de622b16c6a3df79d099abc9ddf',max_branches=192))
