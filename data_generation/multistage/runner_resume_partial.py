"""Resume only k2/k3 of two interrupted, already sampled native opening roots."""
import argparse
from collections import deque
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import traceback
import zlib

import imageio.v2 as imageio
import numpy as np

from gap_branches import movie_frame
from multi_scene import prepare
from policy_io import ActorClient,prepare_observation,sample_seed
from runner_labels import branch_labels
from runner_state import NativeSnapshot,portable
from withdrawal_roots import CAMERA_STATE

ROOT_IDS=tuple(f'right-entry-extra-train-{i:03d}-numbered-b-open_0' for i in (2,4))


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(portable(value),indent=2,allow_nan=False)+'\n');temporary.replace(path)
def receipt(path):
    data=Path(path).read_bytes()
    return {'bytes':len(data),'crc32':f'{zlib.crc32(data)&0xffffffff:08x}'}
def history(obs):return {k:np.asarray(obs[k]).copy() for k in CAMERA_STATE}


def compare(a,b):
    """Exact numeric/cache evidence only; no physical suffix or actor replay."""
    differences=[];maximum=0.
    def visit(x,y,path):
        nonlocal maximum
        if isinstance(x,dict) and isinstance(y,dict):
            if set(x)!=set(y):differences.append(path+':keys')
            for key in set(x)&set(y):visit(x[key],y[key],path+'/'+str(key))
        elif isinstance(x,(list,tuple)) and isinstance(y,(list,tuple)):
            if len(x)!=len(y):differences.append(path+':length')
            for i,(xx,yy) in enumerate(zip(x,y)):visit(xx,yy,path+'/'+str(i))
        elif x is None or y is None or isinstance(x,str) or isinstance(y,str):
            if x!=y:differences.append(path)
        else:
            xx,yy=np.asarray(x),np.asarray(y)
            if xx.shape!=yy.shape or not np.array_equal(xx,yy):differences.append(path)
            if xx.shape==yy.shape and xx.size and xx.dtype.kind in 'biuf' and yy.dtype.kind in 'biuf':
                maximum=max(maximum,float(np.max(np.abs(xx.astype(float)-yy.astype(float)))))
    visit(a,b,'')
    return dict(exact=not differences,max_abs=maximum,different_paths=differences[:40],different_count=len(differences))


def link_file(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if receipt(source)!=receipt(dest):raise RuntimeError('Existing output differs: '+str(dest))
        return 'existing_identical'
    try:os.link(source,dest);return 'hardlink_original_read_only_usage'
    except OSError:shutil.copy2(source,dest);return 'byte_copy'


def restore_root(source,root_id,destination):
    rootdir=source/'roots'/root_id;root=read(rootdir/'root.json')
    episode=source/'episodes'/root['episode_id'];entry=read(episode/'entry.json')
    if root_id not in ROOT_IDS or root['frame']!=10 or root['query_index']!=0 or root['stage_at_root']!='open':
        raise ValueError('This recovery is restricted to the two authorized frame-10 opening roots')
    with np.load(episode/'trajectory.npz',allow_pickle=False) as z:
        applied=z['actions'].copy();phases=z['phase'].astype(str).tolist()
    if applied.shape!=(11,7) or phases!=['reset']+['settle']*10:
        raise ValueError('Saved path is not the documented ten-step root preparation')
    with np.load(rootdir/'root_state.npz',allow_pickle=False) as z:
        saved={k:z[k].copy() for k in z.files}
    original_memory=read(rootdir/'root_memory.json')
    np.random.seed(entry['seed']);env,obs,monitor,spec=prepare(entry)
    try:
        hist=deque([history(obs)],maxlen=6)
        for action in applied[1:]:
            obs,_,_,_=env.step(action.tolist());hist.append(history(obs))
        snap=NativeSnapshot(env,monitor,obs,hist)
        current_memory=snap.evidence()
        checks={'integration':compare(saved['integration'],snap.integration),
                'physics':compare(saved['physics'],snap.physics),
                'controller':compare(original_memory['controller'],current_memory['controller']),
                'gripper':compare(original_memory['gripper_action'],current_memory['gripper_action']),
                'robot_history':compare(original_memory['robot_history'],current_memory['robot_history']),
                'task_clock':compare(original_memory['task_clock'],current_memory['task_clock']),
                'observable_cache':compare(original_memory['observables'],current_memory['observables']),
                'monitor_history':compare(original_memory['monitor'],current_memory['monitor']),
                'task_spec':compare(root['task_spec'],spec)}
        for key in CAMERA_STATE:
            checks['history:'+key]=compare(saved['history_native_'+key],np.stack([h[key] for h in hist]))
        evidence=dict(root_id=root_id,recovered_utc=datetime.now(timezone.utc).isoformat(),
            preparation='exact ten saved settle commands from the original seeded scene',
            new_root_proposals_sampled=0,old_candidates_replayed=0,checks=checks,
            passed=all(c['exact'] for c in checks.values()))
        write(destination/'restoration.json',evidence)
        if not evidence['passed']:
            raise RuntimeError('Saved root recovery mismatch: '+', '.join(k for k,v in checks.items() if not v['exact']))
        return env,monitor,spec,snap,root,entry
    except Exception:
        env.close();raise


def run_one(source,dest,root_id,url):
    rootdir=source/'roots'/root_id;folder=dest/root_id
    if (folder/'complete.json').exists():
        print('ALREADY_COMPLETE',root_id,flush=True);return
    folder.mkdir(parents=True,exist_ok=True)
    provenance={}
    for name in ('root.json','root_state.npz','root_memory.json','critic_inputs.npz','proposals.npz'):
        mode=link_file(rootdir/name,folder/name)
        provenance[name]=dict(source=str(rootdir/name),transfer=mode,**receipt(rootdir/name))
    for k in (0,1):
        original=read(rootdir/f'candidate_{k}'/'result.json')
        if not original.get('complete') or original['steps']!=40:raise ValueError('Old candidate incomplete')
        for name in ('physics.npz','actions.npz','result.json','review.mp4'):
            relative=f'candidate_{k}/'+name;mode=link_file(rootdir/relative,folder/relative)
            provenance[relative]=dict(source=str(rootdir/relative),transfer=mode,**receipt(rootdir/relative))
    write(folder/'original_sources.json',provenance)
    env=actor=None
    try:
        env,monitor,spec,snapshot,root,entry=restore_root(source,root_id,folder)
        start_index=len(monitor.accumulator.records)-1
        with np.load(rootdir/'proposals.npz',allow_pickle=False) as z:
            chunks=z['chunks'].copy();seeds=z['seeds'].copy();noise=z['flow_noise'].copy()
        if chunks.shape!=(4,10,7) or seeds.tolist()!=root['candidate_seeds']:
            raise ValueError('Original candidate ordering mismatch')
        actor=ActorClient(url);write(folder/'resumed_actor.json',actor.metadata)
        for k in (2,3):
            candidate=folder/f'candidate_{k}'
            if (candidate/'result.json').exists():continue
            if candidate.exists() and any(candidate.iterdir()):
                raise RuntimeError('An incomplete NEW recovery candidate exists; use a new recovery destination')
            candidate.mkdir(exist_ok=True)
            current,hist=snapshot.restore();applied=[];proposed=[];all_chunks=[];all_seeds=[];all_noise=[]
            with imageio.get_writer(str(candidate/'review.mp4'),fps=20,codec='libx264',macro_block_size=1) as video:
                video.append_data(movie_frame(current))
                for j in range(8):
                    seed=int(seeds[k]) if j==0 else sample_seed(entry['seed'],root['query_index']+100000+j)
                    if j==0:chunk,flow=chunks[k],noise[k]
                    else:chunk,flow,_=actor.infer(prepare_observation(current,root['vlm_spec']['prompt']),seed)
                    all_chunks.append(chunk);all_seeds.append(seed);all_noise.append(flow)
                    for action in chunk[:5]:
                        current,_,_,_=env.step(action.tolist());hist.append(history(current))
                        applied.append(action.copy());proposed.append(action.copy());video.append_data(movie_frame(current))
            label=branch_labels(monitor,spec,start_index,root['stage_at_root'],root['initial_fallen'])
            label.update(candidate=k,seed=int(seeds[k]),steps=len(applied),first_candidate_steps=5,
                         complete=len(applied)==40,source_kind='natural_policy')
            arrays=monitor.arrays()
            np.savez_compressed(candidate/'physics.npz',**{key:a[start_index:] for key,a in arrays.items()})
            np.savez_compressed(candidate/'actions.npz',applied=applied,proposed=proposed,
                chunks=all_chunks,continuation_seeds=all_seeds,flow_noise=all_noise)
            write(candidate/'result.json',label)
            print('RESUMED_CANDIDATE_COMPLETE',root_id,k,label['progress_m'],label['risk'],flush=True)
        for relative,expected in provenance.items():
            if receipt(rootdir/relative)!={k:expected[k] for k in ('bytes','crc32')}:
                raise RuntimeError('Original source unexpectedly changed')
        complete=[read(folder/f'candidate_{k}'/'result.json') for k in range(4)]
        write(folder/'complete.json',complete)
        write(folder/'manifest.json',dict(schema='multistage_native_k4_v1',root='root.json',inputs='critic_inputs.npz',
            proposals='proposals.npz',family_id=root['family_id'],split=root['split'],
            candidate_results=[f'candidate_{k}/result.json' for k in range(4)],
            candidate_traces=[f'candidate_{k}/physics.npz' for k in range(4)],
            truth_inputs=False,realized_outcomes=True,natural_k4=True,teacher_prepared=False,
            repair_receipt='repair_receipt.json'))
        write(folder/'repair_receipt.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),root_id=root_id,
            reused_candidates=[0,1],newly_executed_candidates=[2,3],new_root_proposals_sampled=0,
            original_partial_candidate2_preserved=True,restoration='restoration.json',original_sources='original_sources.json',
            original_labels_unchanged=True,residual_used=False,stage_and_continuation_unchanged=True,
            source_code={str(Path(__file__)):receipt(__file__)},
            label_source=receipt(Path(__file__).with_name('runner_labels.py'))))
        print('REPAIRED_ROOT_COMPLETE',root_id,flush=True)
    except Exception:
        write(folder/'recovery_error.json',dict(utc=datetime.now(timezone.utc).isoformat(),traceback=traceback.format_exc()))
        raise
    finally:
        if actor is not None:actor.close()
        if env is not None:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--root',choices=ROOT_IDS);parser.add_argument('--url',default='ws://127.0.0.1:8036')
    args=parser.parse_args()
    if args.source.resolve()==args.output.resolve() or args.source.resolve() in args.output.resolve().parents:
        raise ValueError('Recovery output must be outside the original batch')
    for root_id in ((args.root,) if args.root else ROOT_IDS):run_one(args.source,args.output,root_id,args.url)


if __name__=='__main__':main()
