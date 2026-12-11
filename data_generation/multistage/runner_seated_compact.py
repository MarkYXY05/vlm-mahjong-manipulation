"""One preregistered supported compact root from train004-a's recorded source."""
import argparse
from collections import deque
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from multi_scene import prepare
from multi_vision import mark_at_query
from policy_io import ActorClient,prepare_observation,sample_seed
from runner_labels import metrics
from runner_multistage import collect_branch,history_obs
from runner_resume_partial import compare,receipt,read,write
from runner_state import NativeSnapshot,portable
from withdrawal_roots import CAMERA_STATE

CASE='right-entry-extra-train-004-numbered-a'


def link_or_copy(a,b):
    b.parent.mkdir(parents=True,exist_ok=True)
    if b.exists():raise FileExistsError(str(b))
    try:os.link(a,b)
    except OSError:shutil.copy2(a,b)


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def select(source,output):
    ep=source/'episodes'/CASE
    result=read(ep/'result.json');spec=read(ep/'task_spec.json');events=read(ep/'stage_events.json')
    trace=load_npz(ep/'physics.npz');trajectory=load_npz(ep/'trajectory.npz')
    if len(trajectory['actions'])!=result['controls']+1:raise ValueError('Source trajectory incomplete')
    prior_events=result['physical']['first_event_seconds'];t0=float(trace['t'][0])
    existing=[]
    for meta in sorted((source/'roots').glob(CASE+'-*/root.json')):
        root=read(meta)
        existing.append(dict(path=meta.parent,meta=root,complete=(meta.parent/'complete.json').is_file()))
    occupied={r['meta']['frame'] for r in existing}
    eligible=[];inventory=[]
    for qpath in sorted((ep/'queries').glob('*.npz')):
        q=load_npz(qpath);frame=int(q['frame']);prompt=str(q['prompt'])
        preceding=[event for event in events if event['frame']<=frame]
        if not preceding:continue
        event=preceding[-1]
        if event['stage']!='compact':continue
        answer_path=ep/event['vlm_folder']/'response_raw.json';answer=read(answer_path)
        if answer['stage']!='compact' or answer['prompt']!=prompt:continue
        expected_time=t0+frame/20.;index=int(np.argmin(abs(trace['t']-expected_time)))
        if abs(float(trace['t'][index])-expected_time)>1e-8:raise ValueError('No physical sample at query time')
        record={k:v[index] for k,v in trace.items()}
        tokens=metrics(record,spec)
        elapsed=float(trace['t'][index])-t0
        prior={n:bool('fall:'+n in prior_events and prior_events['fall:'+n]<=elapsed+1e-10)
               for n in spec['object_names'] if n!='incoming'}
        valid=bool(tokens['between'] and tokens['supported'] and tokens['row_order']
                   and not tokens['compact_ready'] and not any(prior.values()))
        row=dict(query_index=int(qpath.stem),frame=frame,time_s=float(trace['t'][index]),
                 eligible=valid,tokens=tokens,prior_neighbor_falls=prior,existing_root_frame=frame in occupied)
        inventory.append(row)
        if valid:eligible.append(dict(row=row,q=q,qpath=qpath,answer=answer,answer_path=answer_path,trace_index=index))
    chosen=None;reuse=None
    for item in sorted(eligible,key=lambda a:(a['row']['frame'],a['row']['query_index'])):
        matches=[e for e in existing if e['complete'] and e['meta']['frame']==item['row']['frame']
                 and e['meta']['stage_at_root']=='compact']
        if matches:chosen=item;reuse=matches[0];break
    if chosen is None:
        chosen=next((v for v in sorted(eligible,key=lambda a:(a['row']['frame'],a['row']['query_index']))
                     if not v['row']['existing_root_frame']),None)
    decision=dict(determined_utc=datetime.now(timezone.utc).isoformat(),case_id=CASE,
        rule='train004a_supported_compact_first_v1',source=str(source),candidate_outcomes_read=False,
        source_complete=True,compact_query_inventory=inventory,
        selection=None if chosen is None else chosen['row'],reuse_existing=None if reuse is None else reuse['meta']['root_id'],
        source_receipts={str(p.relative_to(source)):receipt(p) for p in
                         (ep/'result.json',ep/'trajectory.npz',ep/'physics.npz',ep/'stage_events.json')})
    if (output/'selection.json').exists():
        prior=read(output/'selection.json')
        if prior['selection']!=decision['selection'] or prior['reuse_existing']!=decision['reuse_existing']:
            raise RuntimeError('Previously fixed query selection changed')
        decision['determined_utc']=prior['determined_utc']
    write(output/'selection.json',decision)
    return chosen,reuse,existing,spec,trace,trajectory,decision


def restore(source,output,chosen,existing,spec,trace,trajectory):
    ep=source/'episodes'/CASE;entry=read(ep/'entry.json');result=read(ep/'result.json')
    target=chosen['row']['frame'];refreshes=set(result.get('refresh_frames',[]))
    anchors={}
    for item in existing:
        frame=item['meta']['frame']
        if frame<target:anchors.setdefault(frame,[]).append(item)
    np.random.seed(entry['seed']);env,obs,monitor,actual_spec=prepare(entry)
    checks={'task_spec_without_temporary_path':compare(
        {k:v for k,v in spec.items() if k!='bddl_path'},
        {k:v for k,v in actual_spec.items() if k!='bddl_path'})};anchor_checks=[]
    runtime_paths=dict(original_bddl_path=spec.get('bddl_path'),reconstructed_bddl_path=actual_spec.get('bddl_path'),
        note='Temporary filename is runtime provenance, not a physical or policy input; all task fields except this path must match exactly.')
    hist=deque([history_obs(obs)],maxlen=6)
    try:
        for frame,action in enumerate(trajectory['actions'][1:target+1],1):
            obs,_,_,_=env.step(action.tolist());hist.append(history_obs(obs))
            phase=str(trajectory['phase'][frame])
            if phase.startswith(('open_','compact_','insert_','withdraw_','inspect_')):
                monitor.summary()  # Original source's per-policy-step latch update.
            if frame in refreshes:
                obs=env.env._get_observations(force_update=True);hist[-1]=history_obs(obs)
            for anchor in anchors.get(frame,[]):
                snap=NativeSnapshot(env,monitor,obs,hist)
                old=load_npz(anchor['path']/'root_state.npz');memory=read(anchor['path']/'root_memory.json')
                check=dict(frame=frame,root_id=anchor['meta']['root_id'],
                    physics=compare(old['physics'],snap.physics),integration=compare(old['integration'],snap.integration),
                    controller=compare(memory['controller'],portable(snap.controller)))
                anchor_checks.append(check)
                if not all(check[k]['exact'] for k in ('physics','integration','controller')):
                    write(output/'restoration.json',dict(passed=False,anchor_checks=anchor_checks))
                    raise RuntimeError('Prior source branch boundary does not restore exactly')
                # The original source restored this boundary after its K4. Reproduce
                # only that forward/cache operation, never an old candidate.
                obs,hist=snap.restore()
        index=chosen['trace_index'];saved=trace['physics'][index]
        checks['selected_physics']=compare(saved,env.sim.get_state().flatten())
        marked=mark_at_query(obs,chosen['answer']) if bool(chosen['q']['marked']) else obs
        policy=prepare_observation(marked,chosen['answer']['prompt'])
        for key,value in policy.items():
            if key!='prompt':checks['actual_policy_input:'+key]=compare(chosen['q']['policy_'+key.replace('/','_')],value)
        checks['root_tokens']=compare(chosen['row']['tokens'],metrics(monitor.accumulator.records[-1],spec))
        evidence=dict(passed=all(v['exact'] for v in checks.values()),checks=checks,anchor_checks=anchor_checks,runtime_paths=runtime_paths,
            restored_source_frame=target,recorded_actions_replayed=target,old_k4_executed=0,new_vlm_calls=0,
            selected_controller='Reconstructed by exact recorded controls from checked original branch boundaries; no separate selected-query controller archive existed.',
            selected_full_snapshot='Captured now before candidate sampling; one shared snapshot for all K4 branches.')
        write(output/'restoration.json',evidence)
        if not evidence['passed']:raise RuntimeError('Selected source frame or real policy input is not exact')
        if int(chosen['q']['seed'])!=sample_seed(entry['seed'],chosen['row']['query_index']):
            raise RuntimeError('Source candidate0 seed mismatch')
        return env,obs,monitor,hist,policy,entry
    except Exception:
        env.close();raise


def run(args):
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    if read(args.criteria)['case_id']!=CASE:raise ValueError('Wrong eligibility registration')
    criteria_dest=output/'selection_criteria.json'
    if not criteria_dest.exists():shutil.copy2(args.criteria,criteria_dest)
    elif criteria_dest.read_bytes()!=args.criteria.read_bytes():raise ValueError('Eligibility registration differs')
    if (output/'completion.json').exists():raise RuntimeError('This at-most-one-root job already completed')
    deadline=time.monotonic()+args.wait_seconds
    while not (args.source/'episodes'/CASE/'result.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Complete source record is not yet available')
        time.sleep(5)
    chosen,reuse,existing,spec,trace,trajectory,selection=select(args.source,output)
    if chosen is None:
        write(output/'completion.json',dict(status='no_eligible_recorded_query',new_roots=0,new_candidates=0))
        print('NO_ELIGIBLE_SEATED_COMPACT_QUERY',flush=True);return
    if reuse is not None:
        dest=output/reuse['meta']['root_id']
        shutil.copytree(reuse['path'],dest,copy_function=link_or_copy)
        write(output/'completion.json',dict(status='reused_existing_complete_root',root_id=dest.name,
                                           new_roots=0,new_candidates=0,source=str(reuse['path'])))
        print('REUSED_EXISTING_ELIGIBLE_ROOT',dest.name,flush=True);return
    print('SELECTED_PREACTION_QUERY',chosen['row']['query_index'],chosen['row']['frame'],flush=True)
    env=actor=None
    try:
        env,obs,monitor,hist,policy,entry=restore(args.source,output,chosen,existing,spec,trace,trajectory)
        print('SELECTED_ROOT_RESTORED_EXACTLY',chosen['row']['frame'],flush=True)
        actor=ActorClient(args.url)
        tag='seated_compact_q'+str(chosen['row']['query_index']);root_id=CASE+'-'+tag
        scratch=output/'_collection';root=scratch/'roots'/root_id
        root.mkdir(parents=True,exist_ok=True)
        write(root/'eligibility_selection.json',selection)
        first=(chosen['q']['chunk'].copy(),chosen['q']['noise'].copy(),0.)
        collect_branch(scratch,entry,env,monitor,spec,obs,hist,actor,chosen['answer'],
                       chosen['row']['query_index'],chosen['row']['frame'],first,policy,tag)
        metadata=read(root/'root.json');metadata.update(selection_rule='train004a_supported_compact_first_v1',
            generic_root_rule=False,eligibility_selection='eligibility_selection.json',
            source_candidate0_reused=True,root_proposals_newly_sampled=3,
            candidate0_inference_seconds='0 denotes archive reuse; original elapsed time was not recorded')
        write(root/'root.json',metadata)
        reference=root/'source_reference';reference.mkdir()
        shutil.copy2(chosen['qpath'],reference/'query.npz');shutil.copy2(chosen['answer_path'],reference/'vlm_response.json')
        shutil.copy2(args.source/'episodes'/CASE/'entry.json',reference/'entry.json')
        n=chosen['row']['frame']+1
        np.savez_compressed(reference/'applied_source_prefix.npz',**{k:v[:n] for k,v in trajectory.items()})
        shutil.copy2(output/'restoration.json',root/'restoration.json')
        shutil.copy2(criteria_dest,root/'selection_criteria.json')
        destination=output/root_id
        if destination.exists():raise FileExistsError(str(destination))
        root.rename(destination)
        write(output/'completion.json',dict(status='one_new_natural_k4_completed',root_id=root_id,new_roots=1,
            new_candidates=4,new_root_proposals=3,reused_source_candidate0=True,case_id=CASE,
            completed_utc=datetime.now(timezone.utc).isoformat(),source_code=receipt(__file__),
            source_helper=receipt(Path(__file__).with_name('runner_multistage.py')),
            label_helper=receipt(Path(__file__).with_name('runner_labels.py'))))
        print('SEATED_COMPACT_ROOT_COMPLETE',root_id,flush=True)
    finally:
        if actor is not None:actor.close()
        if env is not None:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--criteria',type=Path,required=True);parser.add_argument('--wait-seconds',type=int,default=1800)
    parser.add_argument('--url',default='ws://127.0.0.1:8036')
    run(parser.parse_args())
