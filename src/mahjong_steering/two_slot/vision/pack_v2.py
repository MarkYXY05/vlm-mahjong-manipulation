"""Pack completed real K4 roots using the deployed v1 archive plus visual slot conditioning."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from markerless_crops import track_history
from slot_vision import ANCHORS, OBJECT_IDS, PAIRS, LOCALIZATION_SCHEMA

DOMAIN='markerless_two_slot_v2'
GOAL_CONTEXT_SCHEMA='relative_visual_slot_goal_v1'
GOAL_CONTEXT_FIELDS=['target_minus_eef_x_m','target_minus_eef_y_m','target_minus_eef_z_m',
                     'target_display_u_normalized','target_display_v_normalized',
                     'xyz_valid','pixel_valid','agentview','wrist','designated_slot_valid']
GENERATOR='native_pi05_measured_xy_current_session_cue_two_slot_v2'
LABELS='2s_3d_progress_m_physical_protected_fall_v1'
CONTRACT=dict(scope='deployable',object_localization='image_tracker',object_feature_sources=[],
              goal_source='current_session_pixels_and_camera_calibration',
              object_visibility_source='unique RGB component association; no object truth')


def read(path):return json.loads(Path(path).read_text())


def _write(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def _receipt(path):
    blob=path.read_bytes()
    return dict(bytes=len(blob),crc32='%08x'%(zlib.crc32(blob)&0xffffffff))


def conditioning(localization, current_observation, protected_ids=ANCHORS):
    if localization.get('schema')!=LOCALIZATION_SCHEMA or localization.get('object_ids')!=list(OBJECT_IDS):
        raise ValueError('Wrong localization schema or object order')
    pair=localization.get('selected_pair')
    if not localization.get('selection_ready') or pair not in PAIRS:
        raise ValueError('No usable image-designated slot; do not guess a goal')
    if localization.get('selected_anchor_ids')!=list(PAIRS[pair]):
        raise ValueError('Selected anchor identities do not match the designated pair')
    if len(set(protected_ids))!=len(protected_ids) or set(protected_ids)-set(ANCHORS):
        raise ValueError('Protected IDs must explicitly name existing anchors')
    goal=np.asarray(localization['goal_world_estimate'],float)
    eef=np.asarray(current_observation['robot0_eef_pos'],float)
    if goal.shape!=(3,) or eef.shape!=(3,) or not np.isfinite(np.r_[goal,eef]).all():
        raise ValueError('Invalid observed goal or proprioception')
    pixel=localization.get('goal_pixel_display_768')
    pixel_valid=bool(pixel is not None and np.asarray(pixel).shape==(2,) and np.isfinite(pixel).all()
                     and (np.asarray(pixel)>=0).all() and (np.asarray(pixel)<=767).all())
    normalized=2*(np.asarray(pixel)+.5)/768-1 if pixel_valid else np.zeros(2)
    context=np.r_[goal-eef,normalized,1.,float(pixel_valid),1.,0.,1.].astype(np.float32)
    roles=np.zeros((5,3),np.float32);roles[0,0]=1;roles[[1,3],1]=1;roles[[2,4],2]=1
    selected=np.zeros((5,2),bool)
    for column,name in enumerate(PAIRS[pair]):selected[OBJECT_IDS.index(name),column]=True
    return dict(goal_context=context,roles=roles,slot_anchor_mask=selected,
                object_valid=np.ones(5,bool),active_mask=np.array([n in protected_ids for n in OBJECT_IDS],bool))


def pack_root(group,dest,identity,localization,calibration,*,stage='insert',
              wrist_rig=None,tracked_history=None,protected_ids=ANCHORS):
    """Save one root and return its manifest record; never computes physical labels.

    identity requires family_id, episode_id and split; optional root_id defaults
    to group.name. Physical annotations are read as delivered, not recomputed.
    Supplied tracked_history must originate from the same two causal RGB frames.
    """
    from policy_io import prepare_observation
    if stage not in ('insert','withdraw'):raise ValueError('Unknown task stage')
    if any(not isinstance(identity.get(k),str) or not identity[k] for k in ('family_id','episode_id','split')):
        raise ValueError('identity requires family_id, episode_id and split')
    group,dest=Path(group),Path(dest)
    root_id=identity.get('root_id',group.name)
    if Path(root_id).name!=root_id:raise ValueError('root_id must be a filename-safe ID')
    outcomes=read(group/'complete.json')
    if len(outcomes)!=4 or any(r['candidate']!=k or r['steps']!=40 or r.get('first_candidate_steps',5)!=5
                              for k,r in enumerate(outcomes)):
        raise ValueError('Expected complete matched K4, five-command prefixes and two-second outcomes')
    if any(r.get('censor') or not np.isfinite(r['progress_m']) or set(r['protected_fallen'])-set(ANCHORS) for r in outcomes):
        raise ValueError('Censored/nonfinite outcome or unknown protected object')
    root_meta=read(group/'root.json')
    with np.load(group/'proposals.npz',allow_pickle=False) as z:
        seeds=z['seeds'].astype(np.int64);chunks=z['chunks' if 'chunks' in z else 'chunk'].copy()
    if chunks.shape!=(4,10,7) or seeds.shape!=(4,) or len(set(seeds.tolist()))!=4 or not np.isfinite(chunks).all():
        raise ValueError('Invalid native K4 proposals')
    with np.load(group/'critic_inputs.npz',allow_pickle=False) as z:
        root={k:z[k].copy() for k in z.files}
    actions=root['actions']
    if actions.shape!=(4,5,7) or not np.isfinite(actions).all():raise ValueError('Invalid recorded candidate prefixes')
    frames=root['history_frame_indices'].tolist()
    if len(frames)!=2 or frames[0]<0 or frames[1]-frames[0]!=5:
        raise ValueError('Expected two real history frames one planning cycle apart')
    history=[{k[len('history_native_'):]:v[t] for k,v in root.items() if k.startswith('history_native_')} for t in range(2)]
    scene=[];proprio=[]
    for t,obs in enumerate(history):
        actor=(prepare_observation(obs,str(root['instruction'])) if t==0 else
               {'observation/image':root['fixed_rgb'],'observation/wrist_image':root['wrist_rgb'],
                'observation/state':root['robot_state']})
        scene.append([actor[k].transpose(2,0,1) for k in ('observation/image','observation/wrist_image')])
        proprio.append(actor['observation/state'])
    tracked=track_history(history,localization,calibration,wrist_rig) if tracked_history is None else tracked_history
    images=np.asarray(tracked['object_rgb']);visible=np.asarray(tracked['object_visible'])
    if images.shape!=(2,5,2,3,64,64) or images.dtype!=np.uint8 or visible.shape!=(2,5,2) or visible.dtype!=bool:
        raise ValueError('Invalid crop/visibility tensor')
    if np.any(images[~visible]):raise ValueError('Occluded crops must be zero with visible=false')
    if tracked.get('object_ids')!=list(OBJECT_IDS):raise ValueError('Crop object order differs')
    inputs=conditioning(localization,history[-1],protected_ids)
    arrays=dict(scene_rgb=np.asarray(scene,np.uint8),object_rgb=images,proprio=np.asarray(proprio),
        goal=np.array([stage=='insert',stage=='withdraw',True,False],np.float32),
        object_features=np.empty((2,5,0),np.float32),object_visible=visible,actions=actions,**inputs,
        progress=np.array([r['progress_m'] for r in outcomes],np.float32),progress_valid=np.ones(4,bool),
        violation=np.array([[name in r['protected_fallen'] for name in OBJECT_IDS] for r in outcomes],bool),
        useful=np.array([r['new_stable'] or r['progress_m']>=.005 for r in outcomes],bool),noise_seeds=seeds)
    dest.mkdir(parents=True,exist_ok=True);path=dest/(root_id+'.npz')
    if path.exists() or (dest/(root_id+'-record.json')).exists():raise FileExistsError(path)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temp.replace(path)
    _write(dest/(root_id+'-visible.json'),dict(objects=list(OBJECT_IDS),views=tracked['views'],history_frames=frames,
          boxes_xyxy=tracked['boxes_xyxy'],object_visible=visible.tolist(),mode=tracked['mode'],sensor_source=tracked['sensor_source']))
    record=dict(root_id=root_id,family_id=identity['family_id'],episode_id=identity['episode_id'],split=identity['split'],
        object_ids=list(OBJECT_IDS),source_kind='natural_policy',candidate_seeds=seeds.tolist(),
        restoration_method='same seeded scene and saved applied prefix',restoration_per_frame_compared=False,
        branch_start_time_s=frames[-1]/20,observation_end_time_s=frames[-1]/20,
        archive=path.name,archive_receipt=_receipt(path),task_domain=DOMAIN,goal_context_schema=GOAL_CONTEXT_SCHEMA,
        selected_pair=localization['selected_pair'],selected_anchor_ids=localization['selected_anchor_ids'],
        goal_source=CONTRACT['goal_source'],crop_mode=tracked['mode'],stage=stage,
        actor=root_meta.get('actor'),root_frame=root_meta.get('frame',frames[-1]),
        source_receipts={name:_receipt(group/name) for name in ('root.json','complete.json','proposals.npz','critic_inputs.npz')})
    _write(dest/(root_id+'-record.json'),record)
    return record


def manifest(records,split):
    if any(r['split']!=split or r.get('task_domain')!=DOMAIN for r in records):
        raise ValueError('Do not silently pool different splits or task domains')
    return dict(schema='libero_mahjong_critic_v1',split=split,data_kind='real_simulator_branches',k=4,
                generator_id=GENERATOR,label_version=LABELS,sensor_contract=CONTRACT,records=records,
                task_domain=DOMAIN,goal_context_schema=GOAL_CONTEXT_SCHEMA,goal_context_fields=GOAL_CONTEXT_FIELDS,
                goal_pixel_normalization='2*(pixel_center+0.5)/768-1; displayed agentview',
                slot_anchor_columns=['designated_left','designated_right'])


def pack_batch(out,dest,splits=None):
    """Match roots/<case> to episodes/<case>; retain every missing/incomplete reason."""
    out,dest=Path(out),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    rig_path=out/'wrist_rig.json'
    wrist_rig=read(rig_path) if rig_path.exists() else None
    registry=out/'registry.json'
    cases=(read(registry)['cases'] if registry.exists() else
           [read(p/'root.json') for p in sorted((out/'roots').iterdir()) if (p/'root.json').exists()])
    if (out/'additional_sources.json').exists():
        cases=cases+read(out/'additional_sources.json')['cases']
    records={};entries=[]
    for case in cases:
        case_id=case['case_id'];split=case['split']
        if splits is not None and split not in splits:continue
        episode=out/'episodes'/case_id;group=out/'roots'/case_id
        row=dict(case_id=case_id,family_id=case['family_id'],split=split)
        try:
            if not (group/'complete.json').exists():
                result=read(episode/'result.json') if (episode/'result.json').exists() else {}
                row.update(status='not_packed',reason='no_complete_K4',source_termination=result.get('termination'))
                entries.append(row);continue
            meta=read(group/'root.json')
            if 'contact_preference' in case and meta['root_kind'].startswith(('before_','after_')):
                when,kind=meta['root_kind'].split('_',1)
                event=read(episode/'contacts.json')['first'][kind]
                delta=int(event['frame'])-int(meta['frame'])
                if (when=='before' and not 1<=delta<=5) or (when=='after' and not -5<=delta<=0):
                    raise ValueError('Contact outside one policy decision; omit from contact critic training')
            identity=dict(family_id=case['family_id'],episode_id=case_id,split=split,root_id=case_id)
            cached=dest/split/(case_id+'-record.json')
            if cached.exists():
                record=read(cached)
                if record['family_id']!=identity['family_id'] or record['episode_id']!=case_id:
                    raise ValueError('Existing packed record belongs to a different case')
                row['status']='already_packed'
            else:
                record=pack_root(group,dest/split,identity,read(episode/'localization.json'),read(episode/'camera.json'),
                                 stage=meta['stage'],wrist_rig=wrist_rig,protected_ids=tuple(meta.get('protected',ANCHORS)))
                row['status']='packed'
            record=dict(record,archive=split+'/'+record['archive'])
            records.setdefault(split,[]).append(record)
            row['archive']=record['archive']
        except (ValueError,KeyError,FileNotFoundError) as error:
            row.update(status='not_packed',reason=str(error))
        entries.append(row)
    for split,items in records.items():_write(dest/(split+'.json'),manifest(items,split))
    result=dict(task_domain=DOMAIN,entries=entries,packed_roots=sum(len(v) for v in records.values()),
                label_source='delivered complete.json; no outcome recomputation',
                restoration_method='same seeded scene and saved applied prefix')
    _write(dest/'packaging_index.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--split',action='append')
    a=p.parse_args()
    print(json.dumps(pack_batch(a.out,a.dest,a.split),indent=2))


if __name__=='__main__':main()
