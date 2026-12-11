"""Full matched native episodes for the registered 2x2. Derived from the formal B source runner."""
from collections import deque
from pathlib import Path
import platform
import json,sys
import imageio.v2 as imageio
import numpy as np
from scene import make
from native_sensor import sensor
from PIL import Image
from shared_pick import display_rgb
from shared_pick import ApproachConfig,RobotApproach,current_session_point,pixel_at_top,camera_calibration,PointUnavailable
from shared_pick_run import pickup_outcome
from gap_development import held_state,PICK_QUESTION
from gap_overhead import held_hover,GAP_QUESTION
from gap_branches import movie_frame
from grasp_xy import GraspCorridor
from insertion_xy import InsertionGuide
from semantic_episode import ChooseInstruction,request_new_instruction
import semantic_instruction as sem
from pick_study import stage_instruction
from policy_io import ActorClient,sample_seed,prepare_observation,SETTLE_ACTION
from withdrawal_roots import put_json

def read(p):return json.loads(p.read_text())
def semantic(p,record,h,e):
    # Only the task language changes for the second goal geometry.
    original=sem.QUESTION
    if e['task']=='beside':
        sem.QUESTION=original.replace('in the target gap between two neighbors','on the blue tabletop spot beside the protected row').replace('in the correct gap','on the blue spot beside the row')
    try:return sem.answer(p,record,sem.sheet(h[0]['rgb'],h[-1]['rgb']))
    finally:sem.QUESTION=original

def run(p,e):
    dst=p/'families'/e['family'];dst.mkdir(exist_ok=True)
    if (dst/'source.json').exists():return
    settings=read(p/'guide.json');cfg=ApproachConfig(**settings['approach']);env,spec=make(e,p)
    m=None;actor=None;states=[];applied=[];raw=[];phases=[];history=deque(maxlen=6);events={};queries=[];chunks=[];seeds=[];fresh=[];points={};roots={};reason=None;phase='reset';prompt=e['prompt'];cue=None
    try:
        obs=env.reset();m=env.physical_monitor
        with imageio.get_writer(str(dst/'source.mp4'),fps=20,codec='libx264',macro_block_size=1) as mov:
            def record():
                history.append(sensor(obs,env,prompt));states.append(env.get_sim_state().copy());mov.append_data(movie_frame(obs))
            def step(a,r,mode):
                nonlocal obs
                obs,*_=env.step(np.asarray(a).tolist());applied.append(np.asarray(a));raw.append(np.asarray(r));phases.append(mode);record()
            def refresh():
                nonlocal obs
                obs=env.env._get_observations(force_update=True);fresh.append(len(applied));history[-1]=sensor(obs,env,prompt)
            def point(role,question,height):
                evidence=dst/('point_'+role);evidence.mkdir(exist_ok=True)
                if e["loc"]=="vision":
                    value=current_session_point(obs,p/'inbox',evidence,question=question)
                else:
                    value=dict(visible=True,**read(p/'fixed_prior.json')['pixels'][role])
                    Image.fromarray(display_rgb(obs)).save(evidence/'point_native_display.png')
                    put_json(evidence/'point_response_raw.json',value)
                world=pixel_at_top(value,cal,height,cfg);points[role]=dict(answer=value,world=world.tolist(),frame=len(applied))
                return world
            def sample(instruction,decision):
                seed=sample_seed(e['seed'],decision);c,_,_=actor.infer(prepare_observation(obs,instruction),seed)
                queries.append(dict(frame=len(applied),prompt=instruction,index=decision));chunks.append(c);seeds.append(seed);return c
            def snapshot(name):
                if name not in e['windows'] or name in roots:return
                if m.summary()['protected_fallen']:return
                frame=len(applied)
                if any(v['frame']==frame for v in roots.values()):return
                group=dst/name;group.mkdir(exist_ok=True)
                np.savez_compressed(group/'observation.npz',**{k:np.stack([history[0][k],history[-1][k]]) for k in history[0]},history_frames=[frame-5,frame],prompt=prompt)
                roots[name]=dict(frame=frame,t_s=frame/20,guide_phase=guide.phase,opening=guide.opening.snapshot(),routed=cue is not None,
                                 prompt=prompt,semantic=cue,events=m.summary()['first_event_seconds'])
            record()
            for _ in range(10):step(SETTLE_ACTION,SETTLE_ACTION,'settle')
            cal=camera_calibration(env);put_json(dst/'calibration.json',cal);phase='VLM pickup point'
            top=point('incoming',PICK_QUESTION+' The incoming tile is in the foreground pickup area.',.04)
            servo=RobotApproach(env.robots[0],env.sim,top,cfg);phase='open preposition'
            for _ in range(cfg.max_steps):
                a=servo.command()
                if a is None:break
                step(a,a,'open_'+servo.phase)
            if not servo.ready:raise PointUnavailable('preposition_timeout')
            refresh();actor=ActorClient('ws://127.0.0.1:8036');corr=GraspCorridor(servo,top,settings['grasp_corridor']);phase='original VLM XY pickup'
            for d in range(57):
                if not corr.active and held_state(m)[0] and pickup_outcome(m.arrays(),m.summary(),dict(object_names=spec.object_names,criteria=spec.criteria))['upright_lift']:break
                if d==56:raise PointUnavailable('no qualified upright pickup within 280 control steps')
                for a in sample(stage_instruction('B',e['prompt'],m.summary()),d)[:5]:step(corr.action(a)[0],a,'grasp_corridor')
            phase='VLM target point'
            q=GAP_QUESTION if e['task']=='insert' else 'Point at the center of the BLUE tabletop destination beside the protected row. Ignore the held tile. Use the full 768 by 768 image. Return {"visible":true,"u":NUMBER,"v":NUMBER} or {"visible":false} if uncertain.'
            target=point('target',q,0.);phase='held hover'
            for a,mode in held_hover(servo,target,dict(min_pad_height_above_table_m=.101,tolerance_m=.004,dwell_steps=3,max_steps=170,step_m=.012)):step(a,a,mode)
            if not held_state(m)[0]:raise PointUnavailable('lost qualified grasp during hover')
            refresh();guide=InsertionGuide(RobotApproach(env.robots[0],env.sim,target,cfg),target,settings);phase='guided placement';used=0;ix=d
            snapshot('hover')
            first_success_step=None
            while used<280:
                row=m.accumulator.records[-1]
                if m.summary()['protected_fallen']:raise PointUnavailable('protected neighbor fell')
                if used and cue is None and row['bottom_z'][0]-row['table_z']<=.052 and np.all(np.abs(row['positions'][0,:2]-spec.target_xy)<=[.030,.040]):snapshot('entry')
                if cue is not None:snapshot('semantic')
                if first_success_step is not None and used>=first_success_step+40:break
                arr=sample(prompt,ix);ix+=1
                for a in arr[:min(5,280-used)]:
                    if cue is None:
                        try:cmd,_,mode=guide.action(a,request_new_instruction)
                        except ChooseInstruction:
                            if e['cue']=='vision':
                                cue=semantic(p,dst/'cue',history,e)
                            else:
                                cue=dict(phase='withdraw',prompt=read(p/'protocol.json')['fixed_cue'],evidence='fixed instruction on the same measured gate')
                            prompt=cue['prompt'];events['switch_frame']=len(applied);break
                    else:cmd=a;mode='vlm_instruction'
                    step(cmd,a,mode);used+=1
                    if first_success_step is None and m.summary()["success"]:first_success_step=used
                    if first_success_step is not None and used>=first_success_step+40:break
            reason='completed post-success observation' if first_success_step is not None and used>=first_success_step+40 else 'placement budget ended'
    except (PointUnavailable,TimeoutError) as error:reason=str(error)
    finally:
        if actor:actor.close()
        env.close()
    if m is not None:
        summary=m.summary();rows=m.accumulator.records
        np.savez_compressed(dst/'source_physics.npz',**{k:np.stack([r[k] for r in rows]) for k in ('t','positions','bottom_z','table_z','robot_contact','pad_contacts','side_support','base_on_table','tile_contact')})
    np.savez_compressed(dst/'source_controls.npz',actions=applied,raw=raw,states=states,phase=phases,chunks=np.asarray(chunks),seeds=np.asarray(seeds,dtype=np.int64))
    put_json(dst/'source.json',dict(family=e['family'],family_id=e['family_id'],task=e['task'],source_machine=platform.node(),source_kernel=platform.release(),steps=len(applied),force_observation_frames=fresh,roots=roots,points=points,queries=queries,reason=reason,at_stage=phase,events=events,terminal=summary,localization=e['loc'],cue_assignment=e['cue'],semantic_reply=cue))
    print(e['family'],list(roots),reason,flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1]);case=next(e for e in read(root/'protocol.json')['families'] if e['family']==sys.argv[2]);run(root,case)
