from eligibility import eligible_roots
"""Four outcomes from a replayed formal root, including mid-prefix semantic interruptions."""
import json,sys
from collections import deque
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from source_vlm import read,semantic
from native_sensor import sensor
from scene import make
from signature import fingerprint
from replay_rgb import cached_cameras,restore_cameras
from checked_prefix import VerifiedPrefix
from gap_branches import movie_frame
from insertion_xy import InsertionGuide
from shared_pick import RobotApproach,ApproachConfig
from semantic_episode import request_new_instruction,ChooseInstruction
from policy_io import ActorClient,prepare_observation,sample_seed
from native_gap_pilot import distance
from withdrawal_roots import put_json

def branch(p,e,window):
    folder=p/'families'/e['family'];source=read(folder/'source.json')
    if window not in eligible_roots(source):return
    g=folder/window;root=source['roots'][window];frame=root['frame']
    conf=read(p/'guide.json');steps=280 if window in e['long_windows'] else 40
    ip={'hover':10000,'entry':20000,'semantic':30000,'contact':40000}[window];actor=ActorClient('ws://127.0.0.1:8036')
    try:
        with np.load(folder/'source_controls.npz') as z:prefix=z['actions'][:frame];states=z['states'][:frame+1]
        validation=VerifiedPrefix()
        for c in range(4):
            dest=g/('c'+str(c));tmp=g/('.pending-c'+str(c))
            if (dest/'result.json').exists():continue
            tmp.mkdir();env,spec=make(e,p)
            try:
                m=None;obs=env.reset();m=env.physical_monitor;h=deque(maxlen=6);prompt=root['prompt']
                validation.begin(m)
                early=cached_cameras(env,obs) if frame>10 else None
                with np.load(g/'observation.npz') as original:
                    for i in range(frame+1):
                        np.testing.assert_array_equal(env.get_sim_state(),states[i])
                        if early and i==frame-10:restore_cameras(env,early)
                        if i in source['force_observation_frames']:obs=env.env._get_observations(force_update=True)
                        if i>=frame-5:
                            now=sensor(obs,env,prompt);h.append(now)
                            if i in (frame-5,frame):
                                for k,v in now.items():np.testing.assert_array_equal(v,original[k][int(i==frame)])
                        if i<frame:obs,*_=env.step(prefix[i].tolist())
                digest,nstates=validation.finish(m)
                stamp=fingerprint(env,m);ph=m.summary();assert not ph['protected_fallen']
                assert 'success' not in ph['first_event_seconds']
                if (g/'root.json').exists():assert read(g/'root.json')['fingerprint']==stamp
                else:
                    put_json(g/'root.json',dict(family=e['family'],family_id=e['family_id'],split=e['split'],stage=window,frame=frame,fingerprint=stamp,
                            actor=actor.metadata,matched_control_states=frame+1,exact_sensor_frames=[frame-5,frame],state=root))
                if not (g/'proposals.npz').exists():
                    obs0=prepare_observation(obs,prompt);seeds=[sample_seed(e['seed'],ip,k) for k in range(1,5)];choices=[actor.infer(obs0,s) for s in seeds]
                    chunks=np.stack([x[0] for x in choices]);assert len({v[:5].tobytes() for v in chunks})==4
                    np.savez_compressed(g/'proposals.npz',chunks=chunks,seeds=seeds,noise=np.stack([v[1] for v in choices]))
                with np.load(g/'proposals.npz') as z:first=z['chunks'][c];firstseed=int(z['seeds'][c])
                target=np.asarray(source['points']['target']['world'])
                guide=InsertionGuide(RobotApproach(env.robots[0],env.sim,target,ApproachConfig(**conf['approach'])),target,conf)
                guide.phase=root['guide_phase'];guide.opening.restore(root['opening'])
                routed=root['routed'];switch=None;short_reason=None;censor=None;first_count=0
                d0=distance(env,spec);start=len(m.accumulator.records)-1;chunks=[];seeds=[];at=[];applied=[];proposed=[];modes=[];prompts=[];labels={}
                with imageio.get_writer(str(tmp/'dual.mp4'),fps=20,codec='libx264',macro_block_size=1) as mov:
                    mov.append_data(movie_frame(obs))
                    while len(applied)<steps and censor is None:
                        q=len(chunks);seed=firstseed if q==0 else sample_seed(e['seed'],ip+q,0)
                        arr=first if q==0 else actor.infer(prepare_observation(obs,prompt),seed)[0]
                        chunks.append(arr);seeds.append(seed);at.append(len(applied));prompts.append(prompt)
                        for a in arr[:min(5,steps-len(applied))]:
                            if not routed:
                                try:cmd,_,mode=guide.action(a,request_new_instruction)
                                except ChooseInstruction:
                                    switch=len(applied)
                                    if q==0:short_reason='measured opening triggered semantic replan'
                                    try:
                                        cue=semantic(p,tmp/'observer',h,e);prompt=cue['prompt'];routed=True
                                    except TimeoutError as err:censor=str(err)
                                    break
                            else:cmd=a;mode='vlm_instruction'
                            np.testing.assert_array_equal(cmd[2:],a[2:])
                            obs,*_=env.step(cmd.tolist());h.append(sensor(obs,env,prompt));mov.append_data(movie_frame(obs))
                            applied.append(cmd);proposed.append(a);modes.append(mode);first_count+=int(q==0)
                            step=len(applied)
                            if step in (5,40,120,280):
                                v=m.summary();labels[str(step)]=dict(progress_m=d0-distance(env,spec),stable=v['placed_stable'],new_stable=v['placed_stable'] and not ph['placed_stable'],
                                    protected_fallen=v['protected_fallen'],fall_per_object=[bool(v['per_tile'][n]['ever_fallen'] and not ph['per_tile'][n]['ever_fallen']) for n in spec.object_names],
                                    success=v['success'],first_events=v['first_event_seconds'])
                rows=m.accumulator.records[start:];keys=('t','physics','positions','quaternions','side_support','base_on_table','robot_contact','pad_contacts','tile_contact','bottom_z','table_z','tilt_deg','footprint')
                np.savez_compressed(tmp/'physics.npz',**{k:np.stack([r[k] for r in rows]) for k in keys})
                np.savez_compressed(tmp/'actions.npz',chunks=chunks,seeds=seeds,at_step=at,applied=np.asarray(applied).reshape(-1,7),proposed=np.asarray(proposed).reshape(-1,7),mode=modes,prompts=prompts)
                put_json(tmp/'result.json',dict(family=e['family'],family_id=e['family_id'],split=e['split'],window=window,candidate=c,steps=len(applied),scheduled_steps=steps,full_window=len(applied)==steps,first_candidate_steps=first_count,
                    reset_substeps=nstates,integration_prefix_sha256=digest,reference_monitor=validation.reference,short_prefix=first_count<5,short_reason=short_reason,censor=censor,semantic_switch_step=switch,root_frame=frame,fingerprint=stamp,labels=labels))
                tmp.rename(dest)
                print(e['family'],window,c,len(applied),first_count,flush=True)
            finally:env.close()
    finally:actor.close()
if __name__=='__main__':
    import fcntl
    p=Path(sys.argv[1]);e=next(v for v in read(p/'protocol.json')['families'] if v['family']==sys.argv[2]);w=sys.argv[3]
    locks=p/'locks';locks.mkdir(exist_ok=True)
    with (locks/(e['family']+'-'+w+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all((p/'families'/e['family']/w/f'c{i}'/'result.json').exists() for i in range(4)):
            branch(p,e,w)
