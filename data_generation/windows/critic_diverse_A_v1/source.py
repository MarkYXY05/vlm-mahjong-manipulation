import json,sys
from pathlib import Path
from collections import deque
import imageio.v2 as imageio
import numpy as np
from scene import make
from sensors import locate
from shared_pick import camera_calibration,RobotApproach,ApproachConfig,PointUnavailable
from grasp_xy import GraspCorridor
from gap_development import held_state
from gap_overhead import held_hover
from gap_branches import movie_frame
from policy_io import prepare_observation,sample_seed,ActorClient,SETTLE_ACTION
from withdrawal_roots import put_json
from PIL import Image
def sensor(obs,env,prompt):
    inp=prepare_observation(obs,prompt);m=env.sim.model;d=env.sim.data
    ids=[m.camera_name2id(n) for n in ('agentview','robot0_eye_in_hand')]
    return dict(rgb=np.stack([obs[n][::-1,::-1].copy() for n in ('agentview_image','robot0_eye_in_hand_image')]),
                proprio=inp['observation/state'],camera_xyz=d.cam_xpos[ids].copy(),camera_rot=d.cam_xmat[ids].reshape(2,3,3).copy(),fov=m.cam_fovy[ids].copy())
def run(p,e,guide):
    folder=p/'families'/e['family'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'source.json').exists():return
    env,spec=make(e,p);actor=None;actions=[];states=[];root_info={};history=deque(maxlen=6);fresh=[];queries=[];observed={};where='reset';reason=None
    obs=env.reset();m=env.physical_monitor;prompt=e['prompt']
    try:
        with imageio.get_writer(str(folder/'source.mp4'),fps=20,codec='libx264',macro_block_size=1) as mov:
            def record():
                states.append(env.get_sim_state().copy());history.append(sensor(obs,env,prompt));mov.append_data(movie_frame(obs))
            def step(a):
                nonlocal obs
                obs,*_=env.step(np.asarray(a).tolist());actions.append(np.array(a));record()
            def root(name):
                frame=len(actions);dst=folder/name;dst.mkdir()
                prev,now=history[0],history[-1]
                np.savez_compressed(dst/'observation.npz',**{key:np.stack([prev[key],now[key]]) for key in prev},history_frames=[frame-5,frame],prompt=prompt)
                row=m.accumulator.records[-1];root_info[name]=dict(frame=frame,t_s=frame/20,geometry=row['geometry'],tilt_deg=row['tilt_deg'].tolist(),root_events=m.summary()['first_event_seconds'])
            record()
            for i in range(10):step(SETTLE_ACTION)
            cal=camera_calibration(env);rgb=history[-1]['rgb'][0];top,gap,observed=locate(rgb,cal)
            observed.update(calibration=cal,grasp_world=top.tolist(),marker_world=gap.tolist())
            Image.fromarray(rgb).save(folder/'initial.png')
            cfg=ApproachConfig(**guide['approach']);servo=RobotApproach(env.robots[0],env.sim,top,cfg)
            where='open approach'
            for i in range(cfg.max_steps):
                a=servo.command()
                if a is None:break
                step(a)
            if not servo.ready:raise PointUnavailable('preposition timeout')
            obs=env.env._get_observations(force_update=True);fresh.append(len(actions));history[-1]=sensor(obs,env,prompt)
            corridor=GraspCorridor(servo,top,guide['grasp_corridor']);actor=ActorClient('ws://127.0.0.1:8036')
            def policy(instruction,ix):
                seed=sample_seed(e['seed'],ix);a,noise,_=actor.infer(prepare_observation(obs,instruction),seed)
                queries.append(dict(frame=len(actions),seed=seed,prompt=instruction));return a
            where='policy pickup'
            for ix in range(32):
                if not corridor.active and held_state(m)[0]:break
                for a in policy('Pick up the upright mahjong tile.',ix)[:5]:step(corridor.action(a)[0])
            if not held_state(m)[0]:raise PointUnavailable('no qualified held tile within 160 pickup steps')
            where='held carry'
            for a,_ in held_hover(servo,gap,dict(min_pad_height_above_table_m=.101,tolerance_m=.004,dwell_steps=3,max_steps=170,step_m=.012)):step(a)
            if not held_state(m)[0]:raise PointUnavailable('lost held tile before hover')
            where='placement';root('hover')
            for j in range(21):
                row=m.accumulator.records[-1]
                if m.summary()['protected_fallen']:raise PointUnavailable('protected fall before eligible entrance')
                # Require the incoming tile to overlap the physical target mouth in both horizontal dimensions.
                if j and row['bottom_z'][0]-row['table_z']<=.052 and np.all(np.abs(row['positions'][0,:2]-spec.target_xy)<=[.030,.040]):
                    root('entry');break
                if j==20:raise PointUnavailable('entrance not reached within 100 raw place steps')
                for a in policy(prompt,500+j)[:5]:step(a)
    except PointUnavailable as exc:reason=str(exc)
    finally:
        if actor:actor.close()
        env.close()
    np.savez_compressed(folder/'source_controls.npz',actions=actions,states=states)
    put_json(folder/'source.json',dict(family=e['family'],task=e['task'],object_names=list(spec.object_names),protected=list(spec.protected_names),roots=root_info,reason=reason,phase=where,
             force_observation_frames=fresh,points=observed,policy_queries=queries,steps=len(actions),final_events=m.summary()['first_event_seconds']))
    print(e['family'],list(root_info),reason,flush=True)
if __name__=='__main__':
    p=Path(sys.argv[1]);e=next(e for e in json.load(open(p/'protocol.json'))['families'] if e['family']==sys.argv[2])
    run(p,e,json.load(open(p/'guide.json')))
