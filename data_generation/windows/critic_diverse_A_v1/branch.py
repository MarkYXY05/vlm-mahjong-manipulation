"""Counterfactuals at an exact reached root using a five-action unmodified pi05 prefix."""
from pathlib import Path
import json,hashlib,sys
import imageio.v2 as imageio
import mujoco
import numpy as np
from scene import make
from source import sensor
from gap_branches import movie_frame
from policy_io import ActorClient,sample_seed,prepare_observation
from replay_root import _memory
from withdrawal_roots import put_json
from native_gap_pilot import distance
def read(p):return json.loads(p.read_text())
def fingerprint(env,m):
    class Monitor:
        def summary(self):return m.summary()
        def snapshot(self):
            a=m.accumulator
            return dict(n=len(a.records),side=np.nan_to_num(a.side_start,nan=-1),grasp=a.grasp_start,fallen=a.ever_fallen,events=a.events)
    x=_memory(env,Monitor());model=env.sim.model._model
    st=mujoco.mjtState.mjSTATE_INTEGRATION;v=np.empty(mujoco.mj_stateSize(model,st));mujoco.mj_getState(model,env.sim.data._data,v,st);x['integration']=v
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,dict):
            for k in sorted(v):h.update(str(k).encode()+b'\0');visit(v[k])
        elif isinstance(v,(list,tuple)):
            for g in v:visit(g)
        elif isinstance(v,np.ndarray):h.update(str((v.shape,v.dtype)).encode()+np.ascontiguousarray(v).tobytes())
        else:h.update(repr(v).encode()+b'\0')
    visit(x);return h.hexdigest()
def collect(p,e,name):
    folder=p/'families'/e['family'];src=read(folder/'source.json')
    if name not in src['roots']:return
    group=folder/name;frame=src['roots'][name]['frame'];long=(name==e['long_window']);nsteps=280 if long else 40
    with np.load(folder/'source_controls.npz') as z:prefix=z['actions'][:frame];states=z['states'][:frame+1]
    actor=ActorClient('ws://127.0.0.1:8036');idx=10000 if name=='hover' else 20000
    try:
        for c in range(4):
            dest=group/f'c{c}'
            if (dest/'result.json').exists():continue
            pending=group/f'.pending-c{c}';pending.mkdir()
            env,spec=make(e,p)
            try:
                obs=env.reset();m=env.physical_monitor
                with np.load(group/'observation.npz') as saved:
                    for i in range(frame+1):
                        np.testing.assert_array_equal(env.get_sim_state(),states[i])
                        if i in src['force_observation_frames']:obs=env.env._get_observations(force_update=True)
                        if i in (frame-5,frame):
                            now=sensor(obs,env,e['prompt'])
                            for k,a in now.items():np.testing.assert_array_equal(a,saved[k][0 if i<frame else 1])
                        if i<frame:obs,*_=env.step(prefix[i].tolist())
                mem=fingerprint(env,m);ph=m.summary()
                assert not ph['protected_fallen']
                if (group/'root.json').exists():assert read(group/'root.json')['fingerprint']==mem
                else:
                    put_json(group/'root.json',dict(frame=frame,fingerprint=mem,events=ph['first_event_seconds'],object_names=list(spec.object_names),matched_reset_states=frame+1,matched_sensor_frames=[frame-5,frame],task=e['task'],original_dist=distance(env,spec)))
                if not (group/'proposals.npz').exists():
                    inp=prepare_observation(obs,e['prompt']);seeds=[sample_seed(e['seed'],idx,k) for k in range(1,5)];choices=[actor.infer(inp,s) for s in seeds]
                    chunks=np.stack([v[0] for v in choices]);assert len({x[:5].tobytes() for x in chunks})==4
                    np.savez_compressed(group/'proposals.npz',seeds=seeds,chunks=chunks,noise=np.stack([v[1] for v in choices]))
                with np.load(group/'proposals.npz') as z:first=z['chunks'][c];firstseed=int(z['seeds'][c])
                start=len(m.accumulator.records)-1;d0=distance(env,spec);labels={};chunks=[];seeds=[];controls=[]
                with imageio.get_writer(str(pending/'dual.mp4'),fps=20,codec='libx264',macro_block_size=1) as mov:
                    mov.append_data(movie_frame(obs))
                    for q in range(nsteps//5):
                        seed=firstseed if q==0 else sample_seed(e['seed'],idx+q,0)
                        chunk=first if q==0 else actor.infer(prepare_observation(obs,e['prompt']),seed)[0]
                        chunks.append(chunk);seeds.append(seed)
                        for a in chunk[:5]:
                            obs,*_=env.step(a.tolist());controls.append(a);mov.append_data(movie_frame(obs));step=len(controls)
                            if step in (5,40,120,280):
                                last=m.summary();labels[str(step)]=dict(progress_m=d0-distance(env,spec),protected_fallen=last['protected_fallen'],
                                  fall_per_object=[bool(last['per_tile'][n]['ever_fallen'] and not ph['per_tile'][n]['ever_fallen']) for n in spec.object_names],
                                  new_stable=bool(last['placed_stable'] and not ph['placed_stable']),stable=last['placed_stable'],success=last['success'],
                                  first_events=last['first_event_seconds'])
                rows=m.accumulator.records[start:]
                keys=('t','physics','positions','quaternions','side_support','base_on_table','robot_contact','pad_contacts','tile_contact','bottom_z','table_z','tilt_deg','footprint')
                np.savez_compressed(pending/'physics.npz',**{k:np.stack([r[k] for r in rows]) for k in keys})
                np.savez_compressed(pending/'actions.npz',chunks=chunks,applied=controls,seeds=seeds)
                put_json(pending/'result.json',dict(stage=name,family=e['family'],candidate=c,steps=nsteps,first_steps=5,labels=labels,root_frame=frame,fingerprint=mem))
                pending.rename(dest)
                print(e['family'],name,c,nsteps,labels['40']['progress_m'],labels['40']['protected_fallen'],flush=True)
            finally:env.close()
    finally:actor.close()
if __name__=='__main__':
    p=Path(sys.argv[1]);eid=sys.argv[2];e=next(x for x in read(p/'protocol.json')['families'] if x['family']==eid)
    for stage in ['entry','hover']:collect(p,e,stage)
