"""Fill the three missing wide-gap beside-row task/background cells; selected on layout metadata."""
import sys,json
from pathlib import Path
import numpy as np
from scene import coordinates,FACES
from withdrawal_roots import put_json
p=Path(sys.argv[1]);mode=sys.argv[2];plan=p/'wide_beside.json';protocol=p/'protocol.json';old=json.load(open(protocol))
if mode=='plan':
    assert not plan.exists();rng=np.random.default_rng(67582913);es=[]
    for attempt in range(3):
        for j in range(3):
            slot='A'+str(25+j);e=dict(old['families'][j]);e.update(slot=slot,family=slot if not attempt else slot+'r'+str(attempt),seed=293500+100*attempt+j,
                task='beside',gap_mm=80,row_offset_m=.075,prompt='Place the held mahjong tile upright on the blue spot beside the row of standing tiles.',
                target_xy=rng.uniform([-.035,.075],[.075,.155]).tolist(),incoming_xy=rng.uniform([-.14,-.205],[-.045,-.125]).tolist(),
                row_yaw_rad=float(rng.uniform(-.32,.32)),tile_yaw_rad=float(rng.uniform(-.18,.18)),long_window=None,background_xy=[],
                background_zone=['none','near','far'][j],faces=list(rng.choice(FACES,3+[0,2,6][j])))
            for b in range(e['background_count']):
                for _ in range(20000):
                    pt=rng.uniform([-.205,-.015],[.22,.245]);d=float(np.linalg.norm(pt-e['target_xy']))
                    if (j==1 and (d<.065 or d>.17)) or (j==2 and d<.135):continue
                    if min(np.linalg.norm(pt-np.asarray(v)) for v in coordinates(e).values())<.050:continue
                    e['background_xy'].append(pt.tolist());break
                else:raise ValueError(e)
            es.append(e)
    put_json(plan,dict(reason='Metadata-only coverage of previously empty beside/80mm cells, one independent slot per background count. Measured separately from the pre-registered 24-slot A-to-B gate.',max_branches=24,attempts=es))
else:
    rep=int(mode);es=json.load(open(plan))['attempts'];new=[]
    for e in es[rep*3:rep*3+3]:
        slot=e['slot'];prior=[slot if i==0 else slot+'r'+str(i) for i in range(rep)]
        if not all((p/'families'/n/'source.json').exists() and not json.load(open(p/'families'/n/'source.json'))['roots'] for n in prior):continue
        if not any(x['family']==e['family'] for x in old['families']):old['families'].append(e)
        new.append(e['family'])
    tmp=protocol.with_suffix('.tmp');put_json(tmp,old);tmp.replace(protocol);print(' '.join(new))
