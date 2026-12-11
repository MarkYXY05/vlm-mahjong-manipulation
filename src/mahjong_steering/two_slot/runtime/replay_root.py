"""Recover a native decision by reset and exact recorded command replay.

No policy is queried. This reconstructs controller, observable and monitor history
by executing the original path, rather than assigning a saved qpos/qvel vector.
Use ``with restore(episode_dir, decision_index) as root: ...`` or call close().
The native soup check does not certify restoration for a custom Mahjong task.
"""
import argparse
import datetime
import json
from pathlib import Path
import time
import zlib

import numpy as np


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def first_held_decision(episode_dir, suffix_steps=5):
    """Choose the first archived query with current bilateral target contact."""
    path=Path(episode_dir)
    frames=_json(path/'frames.json')
    for decision in _json(path/'decisions.json'):
        metadata=_json(path/decision['metadata_file'])
        index=int(metadata['frame_index'])
        physical=frames[index]['physical']
        last=physical.get('last_sample',{})
        if physical.get('grasped') and last.get('bilateral_contact') and index+suffix_steps<len(frames):
            return int(decision['index'])
    raise ValueError('No recorded held-target query has a complete suffix')


def load_plan(episode_dir, decision_index, suffix_steps=5):
    """Validate command timing and the exact original suffix before making an env."""
    path=Path(episode_dir)
    metadata=_json(path/'meta.json')['metadata']
    receipt=_json(path/'result.json')
    if receipt['status'] not in ('SUCCESS','FAILED'):
        raise ValueError('Replay requires a finalized physical attempt')
    frames=_json(path/'frames.json')
    decisions=_json(path/'decisions.json')
    row=next((r for r in decisions if int(r['index'])==int(decision_index)),None)
    if row is None:
        raise ValueError('Decision index is absent')
    query_meta=_json(path/row['metadata_file'])
    index=int(query_meta['frame_index'])
    if not 0<=index<len(frames) or index+suffix_steps>=len(frames):
        raise ValueError('Decision/suffix extends outside the recorded trajectory')
    with np.load(path/'trajectory.npz',allow_pickle=False) as data:
        trajectory={k:data[k].copy() for k in data.files}
    with np.load(path/row['file'],allow_pickle=False) as data:
        query={k:data[k].copy() for k in data.files}
    times=trajectory['sim_seconds']
    actions=trajectory['actions']
    if len(times)!=len(frames) or actions.shape!=(len(frames),7):
        raise ValueError('Trajectory and frame count disagree')
    if trajectory['action_valid'][0] or not np.all(trajectory['action_valid'][1:index+suffix_steps+1]):
        raise ValueError('Expected reset without action, followed by one actual command per frame')
    if not np.isfinite(times).all() or np.any(np.diff(times)<0) or not np.isfinite(actions).all():
        raise ValueError('Non-finite commands or invalid frame times')
    if abs(float(times[index])-float(query_meta['sim_seconds']))>1e-9:
        raise ValueError('Query time does not match its pre-action frame')
    if not np.array_equal(query['sim_state'],trajectory['sim_state'][index]):
        raise ValueError('Query and trajectory simulator states differ')
    suffix=actions[index+1:index+suffix_steps+1].copy()
    if not np.array_equal(suffix,query['action_chunk'][:suffix_steps]):
        raise ValueError('Recorded next commands are not the original query prefix')
    if int(query_meta.get('metadata',{}).get('prefix',suffix_steps))!=suffix_steps:
        raise ValueError('Requested suffix does not match the original execute-prefix setting')
    return dict(episode=path,entry=metadata,receipt=receipt,frames=frames,trajectory=trajectory,
                decision_index=int(decision_index),query=query,query_metadata=query_meta,frame_index=index,
                sim_seconds=float(times[index]),prefix_actions=actions[1:index+1].copy(),suffix_actions=suffix)


def _copy(value):
    if isinstance(value,np.ndarray):
        return value.copy()
    if isinstance(value,np.generic):
        return value.item()
    if value is None or isinstance(value,(str,bool,int,float)):
        return value
    if isinstance(value,dict):
        return {str(k):_copy(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [_copy(v) for v in value]
    if isinstance(value,set):
        return [_copy(v) for v in sorted(value)]
    if hasattr(value,'__dict__'):
        return copy_memory_fields(value)
    raise TypeError('Unsupported memory value: '+type(value).__name__)


def copy_memory_fields(obj, exclude=()):
    """Copy numeric/controller state, without serializing runtime identities."""
    return {k:_copy(v) for k,v in vars(obj).items() if k not in exclude}


def compare_tree(first, second):
    """Exact comparison plus numerical maxima; no tolerance silently accepts drift."""
    result=dict(exact=True,max_abs=0.,different_paths=[],missing_paths=[])
    def visit(a,b,path):
        if isinstance(a,dict) and isinstance(b,dict):
            for key in sorted(set(a)|set(b)):
                name=path+'/'+str(key) if path else str(key)
                if key not in a or key not in b:
                    result['exact']=False;result['missing_paths'].append(name)
                else:visit(a[key],b[key],name)
            return
        if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
            if len(a)!=len(b):
                result['exact']=False;result['different_paths'].append(path+'/length');return
            for i,(x,y) in enumerate(zip(a,b)):visit(x,y,path+'/'+str(i))
            return
        if a is None or b is None or isinstance(a,str) or isinstance(b,str):
            same=type(a) is type(b) and a==b
        else:
            x,y=np.asarray(a),np.asarray(b)
            same=x.shape==y.shape and np.array_equal(x,y)
            if isinstance(a,np.ndarray) and isinstance(b,np.ndarray):
                same=bool(same and x.dtype==y.dtype)
            if x.shape==y.shape and x.dtype.kind in 'biuf' and y.dtype.kind in 'biuf' and x.size:
                difference=float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64))))
                if np.isfinite(difference):result['max_abs']=max(result['max_abs'],difference)
                else:same=False
        if not same:
            result['exact']=False;result['different_paths'].append(path)
    visit(first,second,'')
    return result


def _memory(env, monitor):
    raw=env.env
    robot=raw.robots[0]
    controller=robot.controller
    observation_fields=('_time_since_last_sample','_current_delay','_current_observed_value','_sampled',
                        '_sampling_rate','_enabled','_active')
    data=env.sim.data
    buffers={name:np.asarray(getattr(data,name)).copy() for name in
             ('ctrl','qacc_warmstart','qfrc_applied','xfrc_applied','mocap_pos','mocap_quat','userdata')
             if getattr(data,name,None) is not None}
    history={k:_copy(v) for k,v in vars(robot).items() if k.startswith('recent_') or k=='torques'}
    monitor_state=monitor.snapshot() if hasattr(monitor,'snapshot') else copy_memory_fields(monitor)
    return dict(controller=copy_memory_fields(controller,exclude=('sim',)),robot_history=history,
                gripper_current_action=robot.gripper.current_action.copy(),sim_buffers=buffers,
                task_clock={k:_copy(getattr(raw,k)) for k in ('timestep','cur_time','done','_obs_cache') if hasattr(raw,k)},
                observables={key:{field:_copy(getattr(value,field)) for field in observation_fields if hasattr(value,field)}
                             for key,value in raw._observables.items()},monitor_state=monitor_state,
                monitor_summary=monitor.summary(),numpy_random_state=_copy(np.random.get_state()))


def _contacts(env):
    contacts=env.sim.data.contact[:env.sim.data.ncon]
    return dict(geom_pairs=np.asarray([[c.geom1,c.geom2] for c in contacts],dtype=np.int32).reshape(-1,2),
                distance=np.asarray([c.dist for c in contacts],dtype=float),
                position=np.asarray([c.pos.copy() for c in contacts],dtype=float).reshape(-1,3),
                frame=np.asarray([c.frame.copy() for c in contacts],dtype=float).reshape(-1,9))


class ReplayRoot:
    """A live reconstructed environment. Close it explicitly or use a with block."""
    def __init__(self,plan,env,obs,monitor,spec):
        self.plan=plan;self.env=env;self.obs=obs;self.monitor=monitor;self.spec=spec
        self.t0=float(env.sim.data.time);self.frame_index=0;self.closed=False
        self.trace=[];self.comparisons=[];self.policy_obs=None
        self.root_memory=None;self.root_inputs=None;self.suffix_memories=[]

    def _measure(self,action,phase):
        from gate_runner import measure, RELEASED
        return measure(self.monitor,self.env,self.t0,action,phase,self.plan['entry']['gate'] in RELEASED)

    def _record(self,physical):
        index=self.frame_index;env=self.env
        physics=env.get_sim_state().copy();nq=env.sim.model.nq;nv=env.sim.model.nv
        expected=self.plan['trajectory']['sim_state'][index]
        with np.load(self.plan['episode']/self.plan['frames'][index]['file'],allow_pickle=False) as saved:
            original_obs={key[4:]:saved[key].copy() for key in saved.files if key.startswith('obs/')}
        comparison=dict(frame_index=index,
                        physics=compare_tree(expected,physics),
                        qpos=compare_tree(expected[1:1+nq],env.sim.data.qpos.copy()),
                        qvel=compare_tree(expected[1+nq:1+nq+nv],env.sim.data.qvel.copy()),
                        absolute_time=compare_tree(float(expected[0]),float(env.sim.data.time)),
                        observation=compare_tree(original_obs,self.obs),
                        monitor=compare_tree(self.plan['frames'][index]['physical'],physical))
        self.comparisons.append(comparison)
        controller=env.robots[0].controller
        self.trace.append(dict(frame_index=index,sim_seconds=float(env.sim.data.time)-self.t0,
                               physics=physics,qpos=env.sim.data.qpos.copy(),qvel=env.sim.data.qvel.copy(),
                               controller_goal_pos=np.asarray(controller.goal_pos).copy(),
                               controller_goal_ori=np.asarray(controller.goal_ori).copy(),
                               gripper_current_action=env.robots[0].gripper.current_action.copy(),
                               contacts=_contacts(env),monitor=physical))
        return comparison

    def _original_step(self,index):
        action=self.plan['trajectory']['actions'][index]
        self.obs,_,_,_=self.env.step(action.tolist())
        self.frame_index=index
        physical=self._measure(action,self.plan['frames'][index]['phase'])
        return self._record(physical)

    def execute_recorded_suffix(self):
        """Execute exactly the archived original prefix; this is not a new trial."""
        if self.closed or self.frame_index!=self.plan['frame_index']:
            raise RuntimeError('Suffix requires the live, untouched reconstructed root')
        for index in range(self.frame_index+1,self.frame_index+1+len(self.plan['suffix_actions'])):
            self._original_step(index)
            self.suffix_memories.append(_memory(self.env,self.monitor))
        return self.monitor.summary()

    def close(self):
        if not self.closed:
            self.env.close()
            self.closed=True

    def __enter__(self):return self
    def __exit__(self,exc_type,exc,tb):self.close()


def restore(episode_dir, decision_index, suffix_steps=5, strict=True):
    """Reset and replay up to a saved query. Default rejects any saved-field drift.

    The returned root owns its environment. Custom Gate3 follows the same API,
    but requires a separate successful task-specific restoration audit before use.
    ``strict=False`` is for reporting diagnostic differences, never acceptance.
    """
    from gate_runner import setup, RELEASED
    from policy_io import prepare_observation
    plan=load_plan(episode_dir,decision_index,suffix_steps)
    np.random.seed(7 if plan['entry']['gate'] in RELEASED else plan['entry']['seed'])
    env=None;root=None
    try:
        env,obs,monitor,spec=setup(plan['entry'])
        root=ReplayRoot(plan,env,obs,monitor,spec)
        root._record(root._measure(None,plan['frames'][0]['phase']))
        for index in range(1,plan['frame_index']+1):
            root._original_step(index)
        root.policy_obs=prepare_observation(root.obs,spec['language'])
        expected={key[11:]:value for key,value in plan['query'].items() if key.startswith('policy_obs/')}
        expected['prompt']=plan['query_metadata']['policy_obs']['prompt']
        root.query_comparison=compare_tree(expected,root.policy_obs)
        root.root_memory=_memory(env,monitor)
        root.root_inputs=_copy(root.policy_obs)
        exact=all(value['exact'] for row in root.comparisons for key,value in row.items() if key!='frame_index') and root.query_comparison['exact']
        if strict and not exact:
            raise ValueError('Reset/action replay differs from the archived trajectory or query input')
        return root
    except BaseException:
        if root is not None:root.close()
        elif env is not None:env.close()
        raise


def _save_tree(path,tree):
    from episode_record import _flatten, _write_json, _write_npz
    arrays={};structure=_flatten(tree,'data',arrays)
    _write_npz(path.with_suffix('.npz'),arrays)
    _write_json(path.with_suffix('.json'),structure)


def _trace_arrays(trace):
    arrays={key:np.stack([row[key] for row in trace]) for key in
            ('frame_index','sim_seconds','physics','qpos','qvel','controller_goal_pos','controller_goal_ori')}
    for row in trace:
        # Native Panda starts with dof=1 memory, then format_action expands it to
        # two finger commands. Preserve both true shapes instead of padding.
        arrays['gripper_current_action/{:06d}'.format(row['frame_index'])]=row['gripper_current_action']
        for key,value in row['contacts'].items():
            arrays['contacts/{:06d}/{}'.format(row['frame_index'],key)]=value
    return arrays


def _receipt(path):
    data=path.read_bytes()
    return dict(bytes=len(data),crc32='{:08x}'.format(zlib.crc32(data)&0xffffffff))


def audit_pair(episode_dir, output_dir, decision_index=None, suffix_steps=5):
    """Run two independent resets sequentially and persist their exact comparison."""
    from episode_record import _write_json, _write_npz
    episode=Path(episode_dir);output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=False)
    decision_index=first_held_decision(episode,suffix_steps) if decision_index is None else int(decision_index)
    plan=load_plan(episode,decision_index,suffix_steps)
    selection=dict(source_episode=episode.name,decision_index=decision_index,frame_index=plan['frame_index'],
                   elapsed_seconds=plan['sim_seconds'],prior_commands=len(plan['prefix_actions']),
                   suffix_commands=suffix_steps,criterion='first archived query with current bilateral target contact' if decision_index==first_held_decision(episode,suffix_steps) else 'explicit decision index',
                   gate=plan['entry']['gate'],layout_id=plan['entry']['layout_id'],flow_seed=plan['query_metadata']['seed'],
                   original_controller_memory_available=False,policy_queried=False,new_motor_trial=False,
                   sources={name:_receipt(Path(__file__).parent/name) for name in
                            ('replay_root.py','gate_runner.py','native_monitor.py','policy_io.py','task_native.py','physical_events.py')},
                   episode_receipts={name:_receipt(episode/name) for name in ('meta.json','result.json','trajectory.npz','frames.json',
                                      'decisions/{:06d}.json'.format(decision_index),'decisions/{:06d}.npz'.format(decision_index))})
    _write_json(output/'selection.json',selection)
    runs=[];start=time.monotonic()
    try:
        for number in (1,2):
            began=time.monotonic()
            root=restore(episode,decision_index,suffix_steps,strict=False)
            try:
                root.execute_recorded_suffix()
                run=dict(trace=root.trace,root_memory=root.root_memory,root_inputs=root.root_inputs,
                         suffix_memories=root.suffix_memories,comparisons=root.comparisons,query_comparison=root.query_comparison,
                         final_policy_obs=None,wall_seconds=time.monotonic()-began)
                from policy_io import prepare_observation
                run['final_policy_obs']=prepare_observation(root.obs,root.spec['language'])
                model=root.env.sim.model
                run['model']=dict(nq=int(model.nq),nv=int(model.nv),na=int(model.na),
                                  physics_timestep=float(model.opt.timestep),control_freq=float(root.env.env.control_freq),
                                  controller=root.env.robots[0].controller.name,use_delta=bool(root.env.robots[0].controller.use_delta))
                _write_npz(output/'replay_{}_trajectory.npz'.format(number),_trace_arrays(root.trace))
                _save_tree(output/'replay_{}_root'.format(number),dict(memory=root.root_memory,policy_obs=root.root_inputs))
                _save_tree(output/'replay_{}_suffix'.format(number),dict(memories=root.suffix_memories,final_policy_obs=run['final_policy_obs']))
                _write_json(output/'replay_{}_comparisons.json'.format(number),dict(frames=root.comparisons,query=root.query_comparison,model=run['model']))
                _write_json(output/'replay_{}_monitors.json'.format(number),[row['monitor'] for row in root.trace])
            finally:
                root.close()
            run['closed']=root.closed;runs.append(run)
            print(json.dumps(dict(replay=number,closed=root.closed,control_samples=len(root.trace),wall_seconds=run['wall_seconds'])),flush=True)
        comparisons=dict(full_physics=compare_tree(_trace_arrays(runs[0]['trace']),_trace_arrays(runs[1]['trace'])),
                         root_memory=compare_tree(runs[0]['root_memory'],runs[1]['root_memory']),
                         root_policy_inputs=compare_tree(runs[0]['root_inputs'],runs[1]['root_inputs']),
                         suffix_memory=compare_tree(runs[0]['suffix_memories'],runs[1]['suffix_memories']),
                         final_policy_inputs=compare_tree(runs[0]['final_policy_obs'],runs[1]['final_policy_obs']),
                         monitor_path=compare_tree([r['monitor'] for r in runs[0]['trace']],[r['monitor'] for r in runs[1]['trace']]))
        original=[]
        for run in runs:
            groups={}
            for key in ('physics','qpos','qvel','absolute_time','observation','monitor'):
                values=[row[key] for row in run['comparisons']]
                groups[key]=dict(exact=all(v['exact'] for v in values),max_abs=max(v['max_abs'] for v in values),
                                 mismatching_frames=[row['frame_index'] for row in run['comparisons'] if not row[key]['exact']])
            groups['query_input']=run['query_comparison'];original.append(groups)
        passed=all(v['exact'] for v in comparisons.values()) and all(v['exact'] for run in original for v in run.values())
        result=dict(status='PASS' if passed else 'MISMATCH',selection=selection,
                    original_vs_replays=original,replay1_vs_replay2=comparisons,
                    original_controller_memory_comparison='UNAVAILABLE: original episode did not archive controller/history memory; compared across the two independent replays only.',
                    controller_history_fields=sorted(runs[0]['root_memory']['controller']),
                    robot_history_fields=sorted(runs[0]['root_memory']['robot_history']),
                    scope='Native soup only; no Mahjong restoration claim, no inference and no new motor success sample.',
                    replay_model=runs[0]['model'],closed_environments=[r['closed'] for r in runs],
                    wall_seconds=time.monotonic()-start,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        _write_json(output/'result.json',result)
        (output/'README.md').write_text(
            '# Native reset/action replay check\n\nStatus: **{}**. Source `{}`, query {}, frame {}, elapsed {:.3f}s.\n\n'.format(
                result['status'],episode.name,decision_index,plan['frame_index'],plan['sim_seconds'])+
            'Two independently reset environments replayed the original initialization, every prior command, and the same original five-command suffix. '
            'No model was queried and no new motor outcome was collected. NPZs retain per-control physics, qpos/qvel, controller goals, gripper memory and all contact pairs/geometry; root and suffix snapshots include controller, robot history, observables and monitor memory.\n\n'
            'The archived episode did not contain original controller/history snapshots. Those are compared between replays; the original comparison covers all saved simulator states, observations, exact RGB/8D query inputs and monitor summaries. '
            'The original archive has control-boundary states, not a 500Hz state path, so no original full-substep equality is claimed. This result is specific to native soup and does not validate Mahjong restoration.\n',encoding='utf8')
        return result
    except BaseException as exc:
        _write_json(output/'error.json',dict(error='{}: {}'.format(type(exc).__name__,exc),
                    completed_replays=len(runs),wall_seconds=time.monotonic()-start))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--decision',default='first-held')
    args=parser.parse_args()
    result=audit_pair(args.episode,args.output,None if args.decision=='first-held' else int(args.decision))
    print(json.dumps(dict(status=result['status'],wall_seconds=result['wall_seconds'],output=str(args.output))),flush=True)
    if result['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
