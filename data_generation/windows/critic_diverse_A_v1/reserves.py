"""Replacement attempts for slots without any reached root, independent of candidate outcomes."""
import json,sys
from pathlib import Path
import numpy as np
from scene import coordinates,FACES
from withdrawal_roots import put_json
p=Path(sys.argv[1]);config=json.load(open(p/'protocol.json'))
if sys.argv[2]=='plan':
    rng=np.random.default_rng(67582912);res=[]
    for rep in (1,2):
        for slot in config['families'][:24]:
            e=dict(slot);e.update(family=slot['family']+'r'+str(rep),slot=slot['family'],seed=slot['seed']+1000*rep,
              target_xy=rng.uniform([-.035,.075],[.075,.155]).tolist(),incoming_xy=rng.uniform([-.14,-.205],[-.045,-.125]).tolist(),
              row_yaw_rad=float(rng.uniform(-.32,.32)),tile_yaw_rad=float(rng.uniform(-.18,.18)),background_xy=[],
              faces=list(rng.choice(FACES,3+slot['background_count'])))
            near=slot['background_zone']=='near'
            for j in range(e['background_count']):
                for _ in range(20000):
                    pt=rng.uniform([-.205,-.015],[.22,.245]);d=np.linalg.norm(pt-np.array(e['target_xy']))
                    if (near and (d<.065 or d>.17)) or (not near and d<.135):continue
                    if min(np.linalg.norm(pt-np.asarray(v)) for v in coordinates(e).values())<.050:continue
                    e['background_xy'].append(pt.tolist());break
                else:raise ValueError(e)
            res.append(e)
    assert not (p/'reserves.json').exists()
    put_json(p/'reserves.json',dict(rule='Enroll only when all previous attempts for that slot reached no root. Maximum two backups per slot. Any completed root keeps that slot, irrespective of branch outcomes.',families=res))
else:
    rep=int(sys.argv[2]);res=json.load(open(p/'reserves.json'))['families']
    todo=[]
    for e in res:
        if not e['family'].endswith('r'+str(rep)):continue
        old=[e['slot']]+[e['slot']+'r'+str(k) for k in range(1,rep)]
        if all((p/'families'/n/'source.json').exists() and not json.load(open(p/'families'/n/'source.json'))['roots'] for n in old):
            if not any(v['family']==e['family'] for v in config['families']):config['families'].append(e)
            todo.append(e['family'])
    temp=p/'enrolled.tmp';put_json(temp,config);temp.replace(p/'protocol.json');print(' '.join(todo))
