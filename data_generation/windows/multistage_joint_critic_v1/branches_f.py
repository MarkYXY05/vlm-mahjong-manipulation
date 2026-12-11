"""Counterfactual K4 branches from exactly replayed, visually specified source decisions."""
import json,os,sys,shutil
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from episode import Guide,brief,movie,tojson
from scenes_f import DATA,IDS,read,write,setup
from motor import Client
from outcomes import geometry,error,conditions,return_ok
from policy_io import prepare_observation,sample_seed
from replay_rgb import cached_cameras,restore_cameras

def evaluate_stage(row,b,st,pad,ap,summary,stop):
    g=geometry(row,b)
    if st=='open':return g['open'] and np.all(row['base_on_table'][b['which']])
    if st=='close':return g['closed']
    if st=='pick':return summary['grasped'] and summary['lifted'] and row['pad_contacts'][0].all()
    if st in ('transport','insert'):return summary['placed_stable']
    if st=='withdraw':return pad[2]>=b['table']+.105 and ap>=.045 and not row['robot_contact'].any()
    if st=='return':return b['box'] and return_ok(row['aisle_box_xyz'],b['origin_box']) and not row['aisle_box_contact'][0]
    if st=='park':return b['box'] and stop is not None and np.linalg.norm(row['aisle_box_xyz'][:2]-stop[:2])<=.018 and not row['aisle_box_contact'][0]
    if st=='bypass':return stop is not None and np.linalg.norm(pad[:2]-stop[:2])<=.018
    return False
def stage_error(row,b,st,pad,ap,stop):
    v=error(row,b,st,pad,stop)
    return v+max(0.,.045-ap) if st=='withdraw' and v is not None else v
def run(e,num):
    ep=DATA/'episodes'/e['case_id'];g=ep/'roots'/str(num);r=read(g/'root.json');s=read(ep/'result.json')
    b=s['baseline'];stage=r['stage'];pstop=r['stage_point'];cal=read(DATA/'families'/e.get('view_id',e['family_id'])/'reset.json')['calibration'];f=r['frame']
    with np.load(ep/'trajectory.npz') as a:prefix=a['actions'][:f];states=a['states'][:f+1]
    with np.load(g/'proposals.npz') as a:chunks=a['actions']
    with np.load(g/'history.npz') as z:hist={k:z[k] for k in z.files}
    decisions=read(ep/'decisions.json');history=read(ep/'visual_history.json')
    # The source forces sampling after every semantic handoff and any preposition.
    # At a handoff with zero inserted control steps the current frame is replaced.
    refresh={next((d['frame'] for d in decisions if d['frame']>=v['frame'] and d['stage']==v['answer']['stage']),-1) for v in history}
    long=(e['seed']+(0 if e['slot']=='a' else 2)+num)%4==0;budget=80 if long else 40
    actor=Client()
    try:
        for k in range(4):
            dest=g/f'c{k}'
            if (dest/'result.json').exists():continue
            dest.mkdir(exist_ok=True);env,obs,m,spec=setup(e);early=cached_cameras(env,obs)
            try:
                for i in range(f+1):
                    if i>=1:np.testing.assert_array_equal(env.get_sim_state(),states[i])
                    if i==max(0,f-10):restore_cameras(env,early)
                    if i in refresh:obs=env.env._get_observations(force_update=True)
                    if i in (f-5,f):
                        for name,values in hist.items():np.testing.assert_array_equal(obs[name],values[int(i==f)],err_msg=f'{name} frame {i} root {f} refresh {sorted(refresh)}')
                    if i<f:obs,*_=env.step(prefix[i].tolist())
                guide=Guide(env,r['choice'],r['loc'],cal);guide.restore(r['guide'])
                row=m.accumulator.records[-1];pad,ap=guide.robot.pad_pose()
                initial=stage_error(row,b,stage,pad,ap,pstop);is_done=evaluate_stage(row,b,stage,pad,ap,m.summary(),pstop)
                previous=m.accumulator.ever_fallen.copy();start=len(m.accumulator.records)-1
                mask,_=conditions(row,b,stage,r['physical_seated'],None,e['box_permission']);ever=np.zeros_like(mask);latched=False;first_handoff=None
                if stage=='return' and b['box']:mask[-1,4]=True
                actions=[];native=[];sequence=[];labels={};new_seated=r['physical_seated'];stable_steps=0
                with imageio.get_writer(str(dest/'dual.mp4'),fps=20,codec='libx264',macro_block_size=1) as vid:
                    vid.append_data(movie(obs))
                    for j in range(budget//5):
                        seed=sample_seed(e['seed'],r['query']+800000+j);sequence.append(r['seeds'][k] if j==0 else seed)
                        arr=chunks[k] if j==0 else actor.query(prepare_observation(obs,r['choice']['prompt']),[seed])[0][0]
                        for a in arr[:5]:
                            cmd=guide.action(a,branch=True);offset=len(m.accumulator.records);obs,*_=env.step(cmd.tolist());actions.append(cmd);native.append(a)
                            vid.append_data(movie(obs));row=m.accumulator.records[-1];pad,ap=guide.robot.pad_pose()
                            for rec in m.accumulator.records[offset:]:
                                _,ev=conditions(rec,b,stage,r['physical_seated'],None,e['box_permission']);ever|=ev&mask
                            ever[:5,0]|=m.accumulator.ever_fallen&~previous&mask[:5,0]
                            summ=m.summary();value=stage_error(row,b,stage,pad,ap,pstop);okay=bool(evaluate_stage(row,b,stage,pad,ap,summ,pstop))
                            stable_steps=stable_steps+1 if okay else 0
                            required=20 if stage=='close' else (5 if stage in ('open','withdraw','return','park') else 1)
                            if not is_done and first_handoff is None and stable_steps>=required:
                                first_handoff=dict(step=len(actions),error=value)
                            if len(actions) in (5,40,80):
                                endpoint=ever.copy()
                                if stage=='return' and b['box']:endpoint[-1,4]=not okay
                                final=first_handoff['error'] if first_handoff is not None else value
                                labels[str(len(actions))]=dict(progress_valid=initial is not None and final is not None,progress_m=0. if initial is None or final is None else initial-final,
                                    initial_error_m=initial,endpoint_error_m=value,first_handoff=first_handoff,new_stage_reached=first_handoff is not None,
                                    attained_at_end=okay,lost_after_handoff=first_handoff is not None and not okay,geometry=geometry(row,b),
                                    condition_events=endpoint.tolist(),condition_known=mask.tolist(),fall_per_object=(m.accumulator.ever_fallen&~previous).tolist())
                trace=m.accumulator.records[start:];keys=['t','positions','quaternions','side_support','base_on_table','tile_contact','robot_contact','footprint','pad_contacts']
                if b['box']:keys+=['aisle_box_xyz','aisle_box_contact']
                np.savez_compressed(dest/'physics.npz',**{key:np.stack([x[key] for x in trace]) for key in keys})
                np.savez_compressed(dest/'actions.npz',proposed=native,applied=actions,seeds=sequence)
                write(dest/'result.json',tojson(dict(k=k,stage_at_root=stage,case=e['case_id'],matched_control_states=f,matched_history=[f-5,f],steps=len(actions),first_steps=5,
                    active_at_root=mask,labels=labels,long_preselected=long)))
            finally:env.close()
        print(e['case_id'],num,stage,4,budget,flush=True)
    finally:actor.close()
if __name__=='__main__':
    e=next(x for x in read(DATA/'registry.json')['cases'] if x['case_id']==sys.argv[1]);run(e,int(sys.argv[2]))
