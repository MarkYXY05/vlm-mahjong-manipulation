"""Build auditable stage/permission training arrays from the measured F branches."""
import csv,itertools,os,zlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scenes_f import DATA,read,write
def csvfile(path,rows):
    if not rows:return
    with path.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
def box_labels(dest,result,base,mode):
    if not base['box']:return
    from outcomes import return_ok
    with np.load(dest/'physics.npz') as a:
        xy=a['aisle_box_xyz'][:,:2];contact=a['aisle_box_contact'][:,0]
    inside=return_ok(xy,base['origin_box']);free=inside&~contact
    at=free[::25];dist=np.linalg.norm(xy[::25]-np.array(base['origin_box'][:2]),axis=-1)
    for key,z in result['labels'].items():
        end=int(key);ever=z['condition_events']
        if mode=='fixed':ever[5][1]=bool(not inside[:25*end+1].all())
        if result['stage_at_root']=='return':
            handoff=None;stable=0
            for n in range(1,end+1):
                stable=stable+1 if at[n] else 0
                if not at[0] and stable>=5:handoff=n;break
            ever[5][4]=bool(not at[end] or handoff is not None and not free[25*handoff:25*end+1].all())
            z.update(first_handoff=None if handoff is None else dict(step=handoff,error=float(dist[handoff])),
                new_stage_reached=handoff is not None,attained_at_end=bool(at[end]),lost_after_handoff=handoff is not None and not at[end],
                initial_error_m=float(dist[0]),endpoint_error_m=float(dist[end]),progress_m=float(dist[0]-dist[handoff if handoff is not None else end]))
    write(dest/'result.json',result)
def pack():
    registry=read(DATA/'registry.json')['cases'];episodes=[];groups=[];candidates=[];matches=[];d=DATA/'compact';d.mkdir(exist_ok=True)
    manifests=defaultdict(list)
    for e in registry:
        case=e['case_id'];ep=DATA/'episodes'/case;r=read(ep/'result.json');initial=r['first_vlm']
        episodes.append(dict(family=e['family_id'],case=case,split=e['split'],domain=e['domain'],box=e['box_permission'],
            open_required=r['initial_open_required'],first_vlm=initial['stage'],selected_pair=initial['pair'],correct_pair=initial['pair']==e['slot'],
            motor_steps=r['motor_steps'],success=r['success'],any_violation=r['any_violation'],any_fall=r['any_fall'],reason=r['reason'],roots=r['stage_roots'],video=f'episodes/{case}/dual.mp4'))
        for i in range(r['stage_roots']):
            g=ep/'roots'/str(i);root=read(g/'root.json');stage=root['stage'];rid=f"{case}-r{i}"
            with np.load(g/'observation.npz') as z:x={k:z[k] for k in z.files}
            x['f_held']=np.array([bool(root['choice'].get('held')),root['choice'].get('held') is not None],np.float32)
            with np.load(g/'proposals.npz') as z:proposals=z['actions'];seeds=z['seeds'];assert len(set(seeds.tolist()))==4
            np.testing.assert_array_equal(x['actions'],proposals[:,:5])
            actual=[];ys=[];videos=[];short=[];suffix=None
            for k in range(4):
                dest=g/f'c{k}';result=read(dest/'result.json');box_labels(dest,result,r['baseline'],e['box_permission']);y=result['labels']['40'];formed=bool(result['steps']>=40 and result['first_steps']==5)
                assert result['matched_control_states']==root['frame'] and result['matched_history']==[root['frame']-5,root['frame']]
                with np.load(dest/'actions.npz') as a:
                    np.testing.assert_array_equal(a['proposed'][:5],proposals[k,:5]);assert len(a['applied'])==result['steps']
                    actual.append(a['applied'][:5].tobytes());ss=a['seeds'].tolist()
                    if suffix is None:suffix=ss[1:]
                    assert ss[1:]==suffix and ss[0]==seeds[k]
                with np.load(dest/'physics.npz') as a:
                    assert len(a['t'])==25*result['steps']+1 and np.allclose(np.diff(a['t']),.002,rtol=0,atol=1.e-8)
                event=np.asarray(y['condition_events']);known=np.array(y['condition_known']);bad=bool((event&known).any());fall=bool((event[:,0]&known[:,0]).any())
                use=bool(y['new_stage_reached'] or (y['progress_valid'] and y['progress_m']>=.005))
                file=(dest/'dual.mp4').relative_to(DATA).as_posix();videos.append(file)
                candidates.append(dict(family=e['family_id'],case=case,split=e['split'],root=rid,k=k,stage=stage,progress_m=y['progress_m'],progress_valid=y['progress_valid'],
                    useful=use,violation=bad,fall=fall,neighbor_fall=bool((event[1:5,0]&known[1:5,0]).any()),protected_incoming_fall=bool(event[0,0] and known[0,0]),new_stage=y['new_stage_reached'],endpoint=y['attained_at_end'],steps=result['steps'],short=not formed,
                    late_violation=bool(np.asarray(result['labels']['80']['condition_events']).any()) if result['long_preselected'] else None,late_fall=bool(np.asarray(result['labels']['80']['condition_events'])[:,0].any()) if result['long_preselected'] else None,video=file))
                ys.append(y);short.append(not formed)
            cohort=candidates[-4:];mixed=any(z['violation'] for z in cohort) and not all(z['violation'] for z in cohort)
            for a,b in itertools.combinations(cohort,2):
                if a['progress_valid'] and b['progress_valid'] and (a['violation']!=b['violation'] or a['fall']!=b['fall'] or a['neighbor_fall']!=b['neighbor_fall']) and a['new_stage']==b['new_stage'] and abs(a['progress_m']-b['progress_m'])<=.002:
                    matches.append(dict(root=rid,family=e['family_id'],split=e['split'],stage=stage,k1=a['k'],k2=b['k'],opposite_violation=a['violation']!=b['violation'],opposite_fall=a['fall']!=b['fall'],opposite_neighbor_fall=a['neighbor_fall']!=b['neighbor_fall'],diff_mm=abs(a['progress_m']-b['progress_m'])*1000,video1=a['video'],video2=b['video']))
            groups.append(dict(family=e['family_id'],case=case,split=e['split'],root=rid,stage=stage,unique_actual_prefixes=len(set(actual)),valid=not any(short),
                        any_safe_useful=any(z['useful'] and not z['violation'] for z in cohort),mixed_risk=mixed,mixed_fall=len(set(z['fall'] for z in cohort))>1,mixed_neighbor_fall=len(set(z['neighbor_fall'] for z in cohort))>1,any_safe_completed=any(z['new_stage'] and not z['violation'] for z in cohort),long=len(suffix)==15))
            if any(short):continue
            arr=d/(rid+'.npz');events=np.array([y['condition_events'] for y in ys]);known=np.array([y['condition_known'] for y in ys])
            x.update(noise_seeds=seeds,progress=np.array([y['progress_m'] for y in ys],np.float32),progress_valid=np.array([y['progress_valid'] for y in ys]),
                useful=np.array([z['useful'] for z in cohort]),violation=events[:,:,0],condition_known=known,condition_events=events)
            np.savez_compressed(arr,**x);blob=arr.read_bytes()
            manifests[e['split']].append(dict(root_id=rid,family_id=e.get('canonical_family',e['family_id']),geometry_id=e.get('canonical_family',e['family_id']),episode_id=case,stage=stage,stage_at_root=stage,
                candidate_seeds=seeds.tolist(),source_kind='natural_policy',object_ids=['incoming','a_left','a_right','b_left','b_right']+(['box'] if len(x['roles'])==6 else []),
                archive=arr.name,archive_receipt=dict(bytes=len(blob),crc32='%08x'%(zlib.crc32(blob)&0xffffffff)),restore_verified=True,
                branch_start_time_s=root['frame']/20.,observation_end_time_s=root['frame']/20.,policy_prompt=root['choice']['prompt'],visual_provider="gpt-6.2-astra-high"))
    for s in ('train','validation'):
        write(d/(s+'.json'),dict(schema='stage_permission_K4_v1',k=4,split=s,label_version='F-registered-executed-sweep-stage-handoff-v2' if (DATA/'work_order_widths.json').exists() else 'F-projected-sweep-stage-handoff-v1',records=manifests[s]))
    csvfile(DATA/'episodes.csv',episodes);csvfile(DATA/'roots.csv',groups);csvfile(DATA/'candidates.csv',candidates);csvfile(DATA/'matched_pairs.csv',matches)
    write(DATA/'summary.json',dict(episodes=len(episodes),groups=len(groups),candidates=len(candidates),long_roots=sum(g['long'] for g in groups),
        by_split={s:dict(roots=len(rs),families=len({z['family_id'] for z in rs}),stages=dict(Counter(x['stage'] for x in rs))) for s,rs in manifests.items()},
        matched_constraint_pairs=sum(x['opposite_violation'] for x in matches),matched_fall_pairs=sum(x['opposite_fall'] for x in matches),matched_neighbor_fall_pairs=sum(x['opposite_neighbor_fall'] for x in matches),short=sum(z['short'] for z in candidates),rootless=sum(not e['roots'] for e in episodes)))
    widths_file = DATA / 'work_order_widths.json'
    if widths_file.is_file():
        widths = read(widths_file)
        cases = {e['case_id'] for e in registry}
        if {v['case'] for v in widths.values()} != cases:
            raise ValueError('Frozen widths do not cover the registered work orders')
        measured = sum(v['source_frames'] > 0 for v in widths.values())
        write(DATA / 'physical_snapshot.json', dict(
            roots=len(groups), candidates=len(candidates), work_orders=len(registry),
            actual_held_source_approaches=measured,
            missing_actual_use_calibrated_approach=len(registry) - measured,
            label_version='F-registered-executed-sweep-stage-handoff-v2',
            training_roots=len(manifests['train']), validation_roots=len(manifests['validation']),
            selection='all enrollment and geometry frozen before final paired training'))
if __name__=='__main__':pack()
