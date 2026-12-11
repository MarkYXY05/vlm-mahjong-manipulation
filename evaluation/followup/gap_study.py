"""Paired post-grasp instruction test on new two-gap layouts."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from carry_study import CarryTeacher, tile_name
from endpoints import Endpoints
from episode import movie
from policy_io import ActorClient, SETTLE_ACTION, prepare_observation, sample_seed
from real_faces import style_entry
from scenes_f import make_orders, setup
from shared_pick import camera_calibration
from visual import image_at
from work_orders import active_order


LIMIT = .050
ARMS = ('names','side','waypoint','scripted')


def register(out, previous):
    existing = {json.loads(line)['seed'] for path in previous for line in path.read_text().splitlines()}
    entries = []
    for i,profile in enumerate((1,1,3,5,1,1,5,3),1):
        seed = 681208000+i
        family = f'gap-eval-{i:02}'
        assert seed not in existing
        entry = style_entry(make_orders('validation',profile,{'layout_seed':seed,'family_id':family})[0])
        entry.update(family_id=family,case_id=family)
        layout = entry['layout']
        rng = np.random.default_rng(seed)
        source = rng.uniform([-.146,-.038],[-.104,.038])
        layout.update(layout_id=family,incoming_xy=source.tolist(),tile_yaw_rad=float(rng.uniform(-.18,.18)))
        if 'obstacle' in layout:
            # Balance which target has a blocker on its direct route.
            slot = 'a' if i in (3,7) else 'b'
            target = np.asarray(layout['slots'][slot]['center_xy'])
            layout['obstacle'].update(approach_to=slot,xy=(source+.60*(target-source)).tolist())
        entry['language'] = order(entry,'a')['language']
        entry['end_condition']='insert_withdraw'
        entries.append(entry)
    out.write_text('\n'.join(json.dumps(e) for e in entries)+'\n')


def order(entry,target,side=None):
    e = deepcopy(entry)
    e['slot'] = target
    left,right=[tile_name(e['faces'][n]) for n in e['layout']['slots'][target]['neighbors']]
    source = tile_name(e['faces']['incoming'])
    hint=f' on the {side} side of the fixed camera view' if side else ''
    e['language']=f'Pick up the isolated loose {source} tile and insert it upright between the {left} and {right} tiles{hint}. Leave the other tiles upright.'
    if e['box_permission']=='fixed':
        e['language']+=' Go around the amber blocker and leave it in place.'
    elif e['box_permission']=='return':
        e['language']+=' Park the amber blocker if needed and return it to its original position.'
    return active_order(e)


def dump(path,row):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def reset(entry):
    env,obs,mon,spec=setup(entry)
    for _ in range(10):
        obs,*_=env.step(SETTLE_ACTION.tolist())
    return env,obs,mon,spec


def camera_point(xyz,cal,size=768):
    coord=np.asarray(cal['camera_to_world']).T@(np.asarray(xyz)-cal['camera_xyz'])
    scale=size*.5/np.tan(np.deg2rad(cal['vertical_fov_deg'])/2)/(-coord[2])
    return tuple(np.array([(size-1)*.5]*2)-scale*coord[:2])


def annotate(env,mon,entry,folder):
    cal=camera_calibration(env)
    record=mon.accumulator.records[-1]
    model=env.sim.model
    raw=image_at(env,'agentview')
    Image.fromarray(raw).save(folder/'fixed.png')
    frame=Image.fromarray(raw)
    draw=ImageDraw.Draw(frame)
    try:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    except OSError:
        font=ImageFont.load_default()
    slots={}
    for slot,color in [('a','#ffcd48'),('b','#50daef')]:
        data=entry['layout']['slots'][slot]
        center=camera_point(np.r_[data['center_xy'],record['table_z']+.02],cal)
        labels=[]
        for name in data['neighbors']:
            body=model.body_id2name(mon.bodies[list(entry['faces']).index(name)])
            assert body.startswith(name+'_'),(name,body)
            ids=[i for i in range(model.ngeom) if model.geom_id2name(i) and model.geom_id2name(i).startswith(name+'_')]
            face=entry['faces'][name]
            prefix=name+('_rim' if face.startswith('dot') else '_stem')
            pips=sum(model.geom_id2name(i).startswith(prefix) for i in ids)
            if face=='bamboo1':
                assert any(model.geom_id2name(i)==name+'_crest' for i in ids),name
            else:
                assert pips==int(face[-1]),(name,face,pips)
            index=mon.spec.object_names.index(name)
            x,y=camera_point(record['positions'][index],cal)
            draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=3)
            # Put each label outside its pair, with a line to the physical tile.
            label=tile_name(face)
            x2=x+(24 if x>center[0] else -92)
            y2=y-36
            draw.line([(x,y),(x2+20,y2+19)],fill=color,width=2)
            draw.text((x2,y2),label,font=font,fill=color,stroke_width=2,stroke_fill='black')
            labels.append({'object':name,'tile':label,'pixel':[x,y]})
        x,y=center
        draw.line([(x,y),(x,y+37)],fill=color,width=3)
        draw.text((x-16,y+39),slot.upper(),font=font,fill=color,stroke_width=2,stroke_fill='black')
        assert min(d['pixel'][0] for d in labels)<x<max(d['pixel'][0] for d in labels),(slot,labels,x)
        slots[slot]={'center_pixel':list(center),'tiles':labels}
    left,right=sorted(slots,key=lambda s:slots[s]['center_pixel'][0])
    slots[left]['side']='left'
    slots[right]['side']='right'
    frame.save(folder/'labels.png')
    dump(folder/'labels.json',slots)
    return slots


def observation_hash(obs):
    data=prepare_observation(obs,'')
    digest=hashlib.sha256()
    for key in sorted(data):
        if key!='prompt':
            digest.update(np.asarray(data[key]).tobytes())
    return digest.hexdigest()


def holding(record,spec):
    return bool(np.all(record['pad_contacts'][0]) and
                record['bottom_z'][0]-record['table_z']>=spec.criteria['lift_clearance_m'])


def prepare(entry,folder,audit=False):
    env,obs,mon,spec=reset(entry)
    folder.mkdir(parents=True,exist_ok=True)
    try:
        annotate(env,mon,entry,folder)
        if audit:
            return
        prefix=CarryTeacher(env,mon,spec)
        initial=env.get_sim_state().copy()
        commands=[]
        stable=0
        centers={k:np.asarray(v['center_xy']) for k,v in entry['layout']['slots'].items()}
        while len(commands)<170:
            command=prefix.command().astype(np.float32)
            obs,*_=env.step(command.tolist())
            commands.append(command)
            row=mon.accumulator.records[-1]
            stable=stable+1 if holding(row,spec) and row['bottom_z'][0]-row['table_z']>=.066 else 0
            if stable>=8:
                assert all(np.linalg.norm(row['positions'][0,:2]-xy)>LIMIT for xy in centers.values())
                assert 'lifted' in mon.accumulator.events
                break
        assert stable>=8,(entry['case_id'],prefix.phase,stable)
        np.savez_compressed(folder/'lift.npz',initial=initial,commands=commands,lift=env.get_sim_state())
        Image.fromarray(movie(obs)).save(folder/'lift.png')
        dump(folder/'fixture.json',dict(ticks=len(commands),hash=observation_hash(obs),
                                       budget=min(100,240-len(commands)),case=entry['case_id']))
    finally:
        env.close()


def trial(entry,target,arm,fixture,out,actor):
    metadata=json.loads((fixture/'fixture.json').read_text())
    labels=json.loads((fixture/'labels.json').read_text())
    selected=order(entry,target,labels[target]['side'] if arm=='side' else None)
    env,obs,mon,spec=reset(entry)
    out.mkdir(parents=True,exist_ok=True)
    try:
        state=np.load(fixture/'lift.npz',allow_pickle=False)
        np.testing.assert_array_equal(env.get_sim_state(),state['initial'])
        route=CarryTeacher(env,mon,spec)
        # Construct the lane for the requested destination without changing reset or prompt inputs.
        centers={k:np.asarray(v['center_xy']) for k,v in entry['layout']['slots'].items()}
        route.target_xy=centers[target]
        route.waypoints=[route.target_xy]
        if route.blocker:
            vec=route.target_xy-route.initial_xy
            vec/=np.linalg.norm(vec)
            lateral=np.array([-vec[1],vec[0]])
            obstacle=np.asarray(route.blocker['xy'])
            if abs((obstacle-route.initial_xy)@lateral)<.045:
                route.waypoints.insert(0,min([obstacle-s*.057*lateral for s in (-1.,1.)],key=lambda xy:abs(xy[1])))
        for command in state['commands']:
            obs,*_=env.step(command.tolist())
        np.testing.assert_array_equal(env.get_sim_state(),state['lift'])
        assert observation_hash(obs)==metadata['hash']
        assert holding(mon.accumulator.records[-1],spec)
        route.phase='carry'
        score=Endpoints(env,mon,spec,selected)
        first=None
        arrival=None
        distances={key:float('inf') for key in centers}
        held_ticks=0
        low_hold=0
        traces=[]
        actions=[]
        seeds=[]
        before_close=False
        with imageio.get_writer(out/'dual.mp4',fps=20,codec='libx264',macro_block_size=1) as video:
            video.append_data(movie(obs))
            for i in range(metadata['budget']):
                if arm=='scripted':
                    command=route.command()
                else:
                    if i%5==0:
                        seed=sample_seed(entry['seed'],i//5+1,1)
                        seeds.append(seed)
                        chunk=actor.infer(prepare_observation(obs,selected['language']),seed)[0]
                    command=chunk[i%5].copy()
                    if arm=='waypoint':
                        command[:2]=route.command()[:2]
                offset=len(mon.accumulator.records)
                obs,*_=env.step(command.tolist())
                score.update(env,offset,i+1,'native_fixed_order')
                video.append_data(movie(obs))
                actions.append(command.tolist())
                before_close=before_close or (command[6]<-.2 and first is None)
                held=False
                for row in mon.accumulator.records[offset:]:
                    if not holding(row,spec):
                        continue
                    held=True
                    xy=row['positions'][0,:2]
                    for key,center in centers.items():
                        distance=np.linalg.norm(xy-center)
                        distances[key]=min(distances[key],float(distance))
                        if first is None and distance<=LIMIT:
                            first=key
                            arrival=i+1
                held_ticks+=int(held)
                low_hold=low_hold+1 if not held else 0
                traces.append({'tick':i+1,'held':held,'gap_first':first,'jaw':float(command[6])})
                if first or low_hold>=20:
                    break
        np.save(out/'actions.npy',np.asarray(actions),allow_pickle=False)
        (out/'trace.jsonl').write_text('\n'.join(json.dumps(t) for t in traces)+'\n')
        result=dict(case=entry['case_id'],target=target,arm=arm,prompt=selected['language'],blocker=entry['box_permission'],
                    first_gap=first,arrival_tick=arrival,correct=first==target,protected_intact=bool(score.final['protected_intact']),
                    ticks=len(actions),prefix_ticks=metadata['ticks'],budget=metadata['budget'],held_ticks=held_ticks,
                    opened_before_arrival=bool(before_close),fixture_hash=metadata['hash'],seeds=seeds,
                    closest_mm={k:round(v*1000,2) if np.isfinite(v) else None for k,v in distances.items()})
        dump(out/'result.json',result)
        print(entry['case_id'],arm,target,first,len(actions),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('register','prepare','audit','evaluate'))
    p.add_argument('manifest',type=Path)
    p.add_argument('--previous',nargs='*',type=Path,default=[])
    p.add_argument('--case')
    p.add_argument('--root',type=Path)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['names','side'])
    args=p.parse_args()
    if args.mode=='register':
        register(args.manifest,args.previous)
    else:
        entry=next(r for r in map(json.loads,args.manifest.read_text().splitlines()) if r['case_id']==args.case)
        path=args.root/'fixtures'/args.case
        if args.mode in ('prepare','audit'):
            prepare(entry,path,args.mode=='audit')
        else:
            actor=ActorClient('ws://127.0.0.1:8036') if any(a!='scripted' for a in args.arms) else None
            try:
                if actor is not None:
                    assert actor.metadata['training_steps']==7000
                for arm in args.arms:
                    for target in 'ab':
                        out=args.root/'rollouts'/args.case/arm/target
                        if not (out/'result.json').exists():
                            trial(entry,target,arm,path,out,actor)
            finally:
                if actor is not None:
                    actor.close()
