"""Register a separate, family-grouped cohort before any policy queries."""
from pathlib import Path
import json,sys
import numpy as np
from scene import build_assets,FACES,coordinates
from withdrawal_roots import put_json

def build(out):
    rng=np.random.default_rng(81262671)
    scenes=[];roots=[]
    pick_order=rng.permutation(250)
    for i in range(250):
        fid=f'B{i+1:03d}'
        split='train' if i<200 else 'validation'
        paired=i<40
        task='beside' if i%3==1 else 'insert'
        gap=52 if 120<=i<160 else [52,66,80][int(pick_order[i])%3]
        angle=float(rng.uniform(-.32,.32));target=rng.uniform([-.035,.075],[.075,.155]).tolist()
        incoming=rng.uniform([-.135,-.18],[-.042,-.11]).tolist();yaw=float(rng.uniform(-.22,.22))
        face=list(rng.choice(FACES,9))
        amount=2 if i%2==0 else 6
        kinds=['none','far','near'] if paired else [['none','far','near'][int(pick_order[i])%3]]
        condition=('background_matched' if paired else ('representative' if i<120 or i>=200 else 'narrow_or_withdraw'))
        for variant,kind in enumerate(kinds):
            count=0 if kind=='none' else amount
            eid=f'{fid}-{kind}'
            windows=['entry','semantic'] if paired or i>=200 else [('semantic' if i%2 else 'entry')]
            if not paired and i>=40 and i<120 and i%8==0:windows=['hover']
            e=dict(family=eid,family_id=fid,split=split,condition=condition,seed=4800000+i*100+variant,
                   target_xy=target,incoming_xy=incoming,row_yaw_rad=angle,tile_yaw_rad=yaw,
                   gap_mm=gap,task=task,background_count=count,background_zone=kind,
                   faces=face[:3+count],background_xy=[],row_offset_m=.075 if task=='beside' else 0.,
                   prompt=('Place the held mahjong tile upright in the gap between the two standing tiles.' if task=='insert' else 'Place the held mahjong tile upright on the blue spot beside the row of standing tiles.'),
                   windows=windows,long_windows=[])
            for j in range(count):
                for _ in range(20000):
                    pt=rng.uniform([-.205,-.025],[.22,.245]);d=np.linalg.norm(pt-target)
                    if (kind=='near' and not .065<d<.17) or (kind=='far' and d<.14):continue
                    if min(np.linalg.norm(pt-v) for v in map(np.asarray,coordinates(e).values()))<.051:continue
                    e['background_xy'].append(pt.tolist());break
                else:raise ValueError(eid)
            scenes.append(e);roots.extend((len(scenes)-1,w) for w in windows)
    for split,n in [('train',40),('validation',10)]:
        groups={}
        for i,w in roots:
            e=scenes[i]
            if e['split']==split:groups.setdefault((w,e['background_count']),[]).append((i,w))
        ordered=[v for k,v in sorted(groups.items())]
        for a in ordered:rng.shuffle(a)
        offsets=rng.random(len(ordered));draw=[]
        for j,a in enumerate(ordered):draw.extend(((h+offsets[j])/len(a),i,w) for h,(i,w) in enumerate(a))
        for _,i,w in sorted(draw)[:n]:scenes[i]['long_windows'].append(w)
    assert len(roots)==500 and len(scenes)==330 and len(set(e['family_id'] for e in scenes))==250
    assert len({(k,tuple(e[k])) for e in scenes for k in ['incoming_xy']})==250
    build_assets(out/'assets')
    put_json(out/'protocol.json',dict(base='3367670f7e48196471037a9035d60c81a0f67419',vm_frontend='7e984f382afc1d66b8897517483206b6dfa265b5',k=4,prime_seed=81262671,
        target=2000,train_roots=400,validation_roots=100,long_roots=50,faces=list(FACES),families=scenes,
        windows=dict(hover='First actual guided placement query after held/hover check',entry='First subsequent placement query inside task target footprint and incoming bottom <=52 mm above tabletop before a protected fall',semantic='First fresh raw policy query after the original measured-opening VLM switch, with actual phase recorded'),
        observer='Current multimodal session. Actual fixed-camera visual points at pickup and while holding. Actual earlier/current fixed and wrist views at measured-opening instruction switch. All original observer receipts retained. No colored top fiducial or automatic point detector.',
        labels='Two seconds from decision, physical protected falls, distance reduction and stable completion. 10% of groups extended to 14 seconds. Prefix steps consumed before interruption stored independently; strictly five-step training requires five consumed current-candidate commands. Pre-switch XY projection and raw command both saved.',
        seeds='Four independent seeds at each root. Continuation seeds paired by query ordinal. Train/validation assigned by original geometry, including matched backgrounds and retries. No dev A roots or 3a roots counted.'))
if __name__=='__main__':
    out=Path(sys.argv[1]);assert not (out/'protocol.json').exists();build(out)
