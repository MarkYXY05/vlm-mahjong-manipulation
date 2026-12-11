"""Continuous native orders and natural same-state K4 opening/compaction branches."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import traceback

import imageio.v2 as imageio
import numpy as np

from gap_branches import movie_frame
from gap_development import held_state
from gap_overhead import held_hover
from grasp_xy import GraspCorridor
from insertion_xy import InsertionGuide
from multi_scene import make_case,prepare
from multi_vision import request_stage,mark_at_query
from policy_io import ActorClient,SETTLE_ACTION,prepare_observation,sample_seed
from shared_pick import ApproachConfig,PointUnavailable,RobotApproach,camera_calibration
from shared_pick_run import pickup_outcome
from slot_vision import request_layout,localize_layout
from withdrawal_roots import CAMERA_STATE
from runner_state import NativeSnapshot,portable
from runner_labels import metrics,stable_final,branch_labels

URL='ws://127.0.0.1:8036'
CONFIG=dict(schema='multistage_native_runner_v1',k=4,prefix=5,horizon=40,
    stage_budgets={'open':120,'compact':120,'withdraw':60,'inspect':40},
    semantic_interval=20,terminal_policy_steps=20,max_semantic_answers=24,max_order_controls=700,
    natural_branch_stages=['open','compact'],roots_per_stage=2,
    root_selection='First live query, then first live query with contact after the first root; no outcome filtering',
    frontend='approved geometric grasp corridor and insertion guide; no learned residual',
    source='natural_policy',split_scope='registered development/train only; no blind test')


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(portable(value),indent=2,allow_nan=False)+'\n');temp.replace(path)
def history_obs(obs):return {k:obs[k].copy() for k in CAMERA_STATE}


def collect_branch(out,entry,env,monitor,spec,obs,hist,actor,answer,query_index,frame,first,policy_input,root_tag):
    name=entry['case_id']+'-'+root_tag
    dest=out/'roots'/name;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():raise RuntimeError('Refusing to replace an existing natural root')
    snapshot=NativeSnapshot(env,monitor,obs,hist)
    first_chunk,first_noise,first_elapsed=first
    chunks=[first_chunk];noises=[first_noise];latencies=[first_elapsed]
    seeds=[sample_seed(entry['seed'],query_index,k) for k in range(4)]
    for seed in seeds[1:]:
        chunk,noise,elapsed=actor.infer(policy_input,seed)
        chunks.append(chunk);noises.append(noise);latencies.append(elapsed)
    chunks=np.stack(chunks)
    np.savez_compressed(dest/'proposals.npz',chunks=chunks,flow_noise=np.stack(noises),seeds=seeds,
                        inference_seconds=latencies)
    np.savez_compressed(dest/'root_state.npz',integration=snapshot.integration,physics=snapshot.physics,
        **{'history_native_'+k:np.stack([h[k] for h in hist]) for k in CAMERA_STATE})
    write(dest/'root_memory.json',snapshot.evidence())
    original=monitor.accumulator.records[-1]
    start_index=len(monitor.accumulator.records)-1
    root=dict(root_id=name,episode_id=entry['case_id'],family_id=entry['family_id'],split=entry['split'],
        source_kind='natural_policy',stage_at_root=answer['stage'],frame=frame,query_index=query_index,
        vlm_spec=answer,object_names=spec['object_names'],task_spec=spec,
        frontend=CONFIG['frontend'],restoration_method='full in-process native snapshot',
        initial_tokens=metrics(original,spec),initial_fallen=monitor.accumulator.ever_fallen.tolist(),
        candidate_seeds=seeds,k=4,prefix=5,horizon=40,control_hz=20,
        continuation='same frozen stage/VLM instruction; seven newly sampled chunks with paired continuation seeds; no new VLM spec in window',
        physical_truth_for_labels_only=True)
    write(dest/'root.json',root)
    np.savez_compressed(dest/'critic_inputs.npz',
        **{'history_native_'+k:np.stack([hist[0][k],hist[-1][k]]) for k in CAMERA_STATE},
        fixed_rgb=policy_input['observation/image'],wrist_rgb=policy_input['observation/wrist_image'],
        robot_state=policy_input['observation/state'],instruction=answer['prompt'],actions=chunks[:,:5],
        stage=answer['stage'],object_names=np.asarray(spec['object_names']),
        source_observation_time_s=float(original['t']),branch_start_time_s=float(original['t']))
    results=[]
    try:
        for k in range(4):
            current,branch_hist=snapshot.restore();d=dest/f'candidate_{k}';d.mkdir()
            applied=[];proposed=[];all_chunks=[];all_seeds=[]
            with imageio.get_writer(str(d/'review.mp4'),fps=20,codec='libx264',macro_block_size=1) as video:
                video.append_data(movie_frame(current))
                for j in range(8):
                    seed=seeds[k] if j==0 else sample_seed(entry['seed'],query_index+100000+j)
                    chunk=chunks[k] if j==0 else actor.infer(prepare_observation(current,answer['prompt']),seed)[0]
                    all_chunks.append(chunk);all_seeds.append(seed)
                    for a in chunk[:5]:
                        current,_,_,_=env.step(a.tolist());branch_hist.append(history_obs(current))
                        applied.append(a.copy());proposed.append(a.copy());video.append_data(movie_frame(current))
            label=branch_labels(monitor,spec,start_index,answer['stage'],root['initial_fallen'])
            label.update(candidate=k,seed=int(seeds[k]),steps=len(applied),first_candidate_steps=5,
                         complete=len(applied)==40,source_kind='natural_policy')
            arrays=monitor.arrays()
            np.savez_compressed(d/'physics.npz',**{n:a[start_index:] for n,a in arrays.items()})
            np.savez_compressed(d/'actions.npz',applied=applied,proposed=proposed,
                                chunks=all_chunks,continuation_seeds=all_seeds)
            write(d/'result.json',label);results.append(label)
        write(dest/'complete.json',results)
        write(dest/'manifest.json',dict(schema='multistage_native_k4_v1',root='root.json',inputs='critic_inputs.npz',
            proposals='proposals.npz',family_id=entry['family_id'],split=entry['split'],
            candidate_results=[f'candidate_{k}/result.json' for k in range(4)],
            candidate_traces=[f'candidate_{k}/physics.npz' for k in range(4)],
            truth_inputs=False,realized_outcomes=True,natural_k4=True,teacher_prepared=False))
        print('NATURAL_K4_COMPLETE',name,[round(r['progress_m'],6) for r in results],flush=True)
    finally:
        restored_obs,restored_hist=snapshot.restore()
    return restored_obs,restored_hist,name


def source(out,entry,do_branches=True,url=URL,protocol_root=None,resume_from=None):
    ep=out/'episodes'/entry['case_id']
    if (ep/'result.json').exists():return read(ep/'result.json')
    if ep.exists() and any(ep.iterdir()):
        raise RuntimeError('Incomplete attempt exists; preserve it and use a new output directory for an explicit retry')
    ep.mkdir(parents=True,exist_ok=True)
    write(ep/'entry.json',entry);write(out/'runner_config.json',CONFIG)
    base=Path(protocol_root) if protocol_root is not None else out.parent
    pc=read(base/'stage2_vm_overhead_v1/protocol.json')
    ic=read(base/'stage2_xy_aperture_vm_v2/protocol.json')
    cfg=ApproachConfig(**pc['approach'])
    np.random.seed(entry['seed']);env,obs,mon,spec=prepare(entry)
    actor=ActorClient(url);write(ep/'task_spec.json',spec);write(ep/'actor.json',actor.metadata)
    hist=deque([history_obs(obs)],maxlen=6)
    actions=[np.zeros(7)];native=[np.zeros(7)];native_valid=[False];phases=['reset']
    stage_times=[];answers=[];roots=[];guidance=[];queries=0;refreshes=[]
    budgets={k:0 for k in CONFIG['stage_budgets']};termination='semantic_budget';error=None
    guide=None;location=None;pickup=False;last_answer=None;roots_by_stage={'open':[],'compact':[]}
    video=imageio.get_writer(str(ep/'source.mp4'),fps=20,codec='libx264',macro_block_size=1)
    if resume_from is None:video.append_data(movie_frame(obs))
    initial_tokens=metrics(mon.accumulator.records[-1],spec)
    write(ep/'initial_tokens.json',dict(tokens=initial_tokens,already_complete=initial_tokens,
                                      note='Reset state predicates; not credited as actions or reached skills'))

    def step(a,phase,proposed=None):
        nonlocal obs
        obs,_,_,_=env.step(np.asarray(a).tolist());hist.append(history_obs(obs))
        actions.append(np.asarray(a).copy());native.append(np.zeros(7) if proposed is None else proposed.copy())
        native_valid.append(proposed is not None);phases.append(phase);video.append_data(movie_frame(obs))

    def refresh():
        nonlocal obs
        obs=env.env._get_observations(force_update=True);hist[-1]=history_obs(obs);refreshes.append(len(actions)-1)

    def query(prompt,answer=None,mark=False):
        nonlocal queries
        index=queries;queries+=1
        actual=mark_at_query(obs,answer) if mark and answer is not None else obs
        inp=prepare_observation(actual,prompt)
        cached=ep/'queries'/f'{index:05d}.npz'
        if resume_from is not None and cached.is_file():
            with np.load(cached,allow_pickle=False) as q:
                if (int(q['seed'])!=sample_seed(entry['seed'],index) or
                    int(q['frame'])!=len(actions)-1 or str(q['prompt'])!=prompt or bool(q['marked'])!=mark):
                    raise RuntimeError('Cached decision does not match the resumed source query')
                for key,value in inp.items():
                    if key!='prompt':
                        np.testing.assert_array_equal(q['policy_'+key.replace('/','_')],value)
                return index,inp,(q['chunk'].copy(),q['noise'].copy(),0.)
        sample=actor.infer(inp,sample_seed(entry['seed'],index))
        q=ep/'queries';q.mkdir(exist_ok=True)
        np.savez_compressed(q/f'{index:05d}.npz',chunk=sample[0],noise=sample[1],seed=sample_seed(entry['seed'],index),
            frame=len(actions)-1,prompt=prompt,marked=mark,
            **{'policy_'+k.replace('/','_'):v for k,v in inp.items() if k!='prompt'})
        return index,inp,sample

    def pickup_and_hover():
        nonlocal pickup,location,guide
        cal=camera_calibration(env);write(ep/'camera.json',cal)
        pointdir=ep/f'localization_{len(answers):03d}'
        reply=request_layout(obs,entry['language'],out/'inbox',pointdir)
        location=localize_layout(reply,cal,cfg);write(pointdir/'localization.json',location)
        if location.get('incoming_top_world_estimate') is None or location.get('goal_world_estimate') is None:
            raise PointUnavailable('incoming_or_goal_unavailable')
        point=np.asarray(location['incoming_top_world_estimate']);gap=np.asarray(location['goal_world_estimate'])
        servo=RobotApproach(env.robots[0],env.sim,point,cfg)
        for _ in range(cfg.max_steps):
            cmd=servo.command()
            if cmd is None:break
            step(cmd,'pick_preposition')
        if not servo.ready:raise PointUnavailable('pick_preposition_timeout')
        refresh();corr=GraspCorridor(servo,point,pc['grasp_corridor']);used=0
        while used<pc['acquisition_budget']:
            if not corr.active and held_state(mon)[0] and pickup_outcome(mon.arrays(),mon.summary(),spec)['upright_lift']:
                pickup=True;break
            index,_,sample=query('Pick up the upright mahjong tile.')
            for offset,a in enumerate(sample[0][:5]):
                pad,_=servo.pad_pose();cmd,changed=corr.action(a)
                guidance.append(dict(decision=index,offset=offset,time_s=float(env.sim.data.time),active=corr.active,
                    changed=changed,pad_world_m=pad.tolist(),point_top_world_m=point.tolist(),
                    proposed=a.tolist(),applied=cmd.tolist(),stage='pick'))
                step(cmd,'guided_pick',a);used+=1
        if not pickup:raise PointUnavailable('no_upright_lift')
        for cmd,phase in held_hover(RobotApproach(env.robots[0],env.sim,gap,cfg),gap,pc['held_hover']):step(cmd,phase)
        if not held_state(mon)[0]:raise PointUnavailable('lost_grip_at_hover')
        refresh();guide=InsertionGuide(RobotApproach(env.robots[0],env.sim,gap,cfg),gap,ic)

    try:
        continued=False
        if resume_from is None:
            for _ in range(pc['settle_steps']):step(SETTLE_ACTION,'settle')
            stage='reset';start_index=0
        else:
            from resume_open_order import restore_open_order
            obs,tr,stage_times,answers,prior,queries=restore_open_order(
                resume_from,ep,entry,env,mon,obs,hist,history_obs)
            actions=tr['actions'];native=tr['proposed'];native_valid=tr['native_valid'];phases=tr['phase']
            budgets['open']=phases.count('open_policy')
            roots_by_stage['open']=list(prior);roots.extend(prior)
            stage='open';start_index=len(answers)-1;continued=True
            video.append_data(movie_frame(obs))
            write(ep/'stage_events.json',stage_times)
        for ai in range(start_index,CONFIG['max_semantic_answers']):
            if len(actions)-1>=CONFIG['max_order_controls']:
                termination='order_control_budget';break
            folder=ep/'vlm'/f'{ai:03d}'
            if continued:
                answer=answers[-1]
                continued=False
            else:
                answer=request_stage(out,folder,hist,entry,stage)
                answers.append(answer)
                stage_times.append(dict(stage=answer['stage'],frame=len(actions)-1,time_s=float(env.sim.data.time),
                                        tokens=metrics(mon.accumulator.records[-1],spec),vlm_folder=str(folder.relative_to(ep))))
                write(ep/'stage_events.json',stage_times)
            if any(n not in spec['object_names'] for k in ('target_instances','allowed_move','protected') for n in answer[k]):
                raise ValueError('VLM returned an unknown object identity')
            stage=answer['stage'];last_answer=answer
            if stage=='pick':
                pickup_and_hover();stage='pick_and_hover_complete';continue
            if stage=='done':
                prompt='Withdraw the open gripper away from the standing tiles and keep the row undisturbed.'
                for _ in range(CONFIG['terminal_policy_steps']//5):
                    _,_,sample=query(prompt)
                    for a in sample[0][:5]:step(a,'terminal_withdraw',a)
                termination='vlm_done_then_real_policy_stability_window';break
            if stage=='insert' and guide is None:
                raise PointUnavailable('insert_requested_without_actual_pick_and_hover')
            if stage in budgets and budgets[stage]>=CONFIG['stage_budgets'][stage]:
                termination=stage+'_budget';break
            remaining=CONFIG['semantic_interval']
            if stage in budgets:remaining=min(remaining,CONFIG['stage_budgets'][stage]-budgets[stage])
            if stage=='insert':
                used=sum(p.startswith('insert') for p in phases)
                remaining=min(remaining,ic['policy_steps']-used)
                if remaining<=0:termination='insert_budget';break
            reobserve=False
            for offset in range(0,remaining,5):
                index,inp,sample=query(answer['prompt'],answer,mark=offset==0)
                if do_branches and stage in roots_by_stage:
                    previous=roots_by_stage[stage]
                    targeted=[spec['object_names'].index(n) for n in answer['target_instances']]
                    touched=bool(targeted and np.any(mon.accumulator.records[-1]['robot_contact'][targeted]))
                    take=(not previous) or (len(previous)==1 and touched)
                    if take:
                        tag=stage+'_'+str(len(previous))
                        obs,hist,name=collect_branch(out,entry,env,mon,spec,obs,hist,actor,answer,index,
                            len(actions)-1,sample,inp,tag)
                        previous.append(name);roots.append(name)
                for a in sample[0][:min(5,remaining-offset)]:
                    cmd=a.copy();control=stage+'_policy'
                    if stage=='insert':
                        def request_again(reason):raise PointUnavailable('fresh_semantic_required:'+reason)
                        try:cmd,_,p=guide.action(a,request_again);control='insert_'+p
                        except PointUnavailable:
                            reobserve=True;break
                    step(cmd,control,a)
                    if stage in budgets:budgets[stage]+=1
                    if mon.summary()['protected_fallen']:
                        termination='protected_tile_fall';break
                if termination=='protected_tile_fall' or reobserve:break
            if termination=='protected_tile_fall':break
        physical=mon.summary()
    except Exception as ex:
        termination=str(ex) if isinstance(ex,PointUnavailable) else 'runtime_error'
        error=traceback.format_exc();(ep/'error.txt').write_text(error)
    finally:
        video.close();actor.close()
        physical=mon.summary();last=metrics(mon.accumulator.records[-1],spec)
        stable=stable_final(mon.accumulator.records,spec)
        np.savez_compressed(ep/'trajectory.npz',actions=actions,proposed=native,native_valid=native_valid,phase=phases)
        np.savez_compressed(ep/'physics.npz',**mon.arrays())
        write(ep/'horizontal_guidance.json',guidance)
        positions=mon.accumulator.records[-1]['positions']-mon.accumulator.records[0]['positions']
        achieved=sorted(set(s['stage'] for s in stage_times))
        result=dict(case_id=entry['case_id'],family_id=entry['family_id'],split=entry['split'],seed=entry['seed'],
            termination=termination,error=error,controls=len(actions)-1,queries=queries,roots=roots,
            stages_reached=achieved,stages_not_reached=[s for s in ('open','pick','insert','compact','withdraw') if s not in achieved],
            initial_tokens=initial_tokens,final_tokens=last,qualified_held=pickup,physical=physical,
            stable_closed_row=stable,scored_predicates_success=bool(stable and not physical['protected_fallen']),
            full_order_success=None,full_order_status='provisional_keep_in_place_threshold_unregistered',
            raw_displacement_xyz_m=positions.tolist(),refresh_frames=refreshes,
            final_vlm=last_answer,source_kind='natural_policy',frontend=CONFIG['frontend'])
        write(ep/'result.json',result);env.close()
    print('SOURCE_COMPLETE',entry['case_id'],termination,'roots',len(roots),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('--index',type=int,required=True)
    p.add_argument('--slot',choices=('a','b'),required=True);p.add_argument('--split',default='development',choices=('development','train'))
    p.add_argument('--source-only',action='store_true')
    p.add_argument('--url',default=URL)
    p.add_argument('--protocol-root',type=Path)
    p.add_argument('--resume-interrupted-open',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    entry=make_case(a.index,a.slot,a.split)
    source(a.out,entry,not a.source_only,a.url,a.protocol_root,a.resume_interrupted_open)


if __name__=='__main__':main()
