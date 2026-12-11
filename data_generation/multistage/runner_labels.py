"""Truth-only stage labels; never supplied to the motor or visual observer."""
import numpy as np


def metrics(record,spec):
    names=spec['object_names']; i=names.index('incoming')
    l,r=[names.index(n) for n in spec['target_pair']]
    axis=np.asarray(spec['row_axis'],float); normal=np.array([-axis[1],axis[0]])
    footprint=np.asarray(record['footprint']); projected=footprint@axis
    lo,hi=projected[l].max(),projected[r].min()
    gaps=np.array([projected[i].min()-lo,hi-projected[i].max()])
    centers=np.asarray(record['positions'])
    center=((lo+hi)/2)*axis+float((centers[l,:2]+centers[r,:2])@normal/2)*normal
    target=np.r_[center,float(record['table_z'])+spec['criteria']['tile_height_m']/2]
    normal_error=float((centers[i,:2]-center)@normal)
    # Inherit the original registered target rectangle's support radius.
    normal_limit=float(np.abs(normal)@np.asarray(spec['criteria']['target_half_size_xy_m']))
    between=bool(np.all(gaps>=-.0005) and abs(normal_error)<=normal_limit)
    supported=bool(record['base_on_table'][i] and not record['side_support'][i] and not record['robot_contact'][i])
    row_order=bool(centers[l,:2]@axis<centers[i,:2]@axis<centers[r,:2]@axis)
    excess=float(np.maximum(gaps-spec['allowed_side_gap_m'],0).sum())
    closed=bool(between and row_order and np.all(gaps<=spec['allowed_side_gap_m']))
    # A recorded robot-geometry proxy, not an unregistered hand collision boundary.
    clearance=float(np.min(np.linalg.norm(centers[:,:2]-np.asarray(record['eef_xyz'])[:2],axis=1)))
    return dict(clear_gap_m=float(hi-lo),open_error_m=max(0.,spec['required_gap_m']-(hi-lo)),
        compact_error_m=excess,side_gaps_m=gaps.tolist(),normal_error_m=normal_error,
        incoming_distance_m=float(np.linalg.norm(centers[i]-target)),target_xyz_m=target.tolist(),
        gap_ready=bool(hi-lo>=spec['required_gap_m']),between=between,supported=supported,
        row_order=row_order,compact_ready=closed,robot_clear=bool(not np.any(record['robot_contact'])),
        eef_row_planar_clearance_proxy_m=clearance)


def stable_final(records,spec):
    if not records:return False
    t=records[-1]['t'];window=spec['criteria']['stable_window_s'];tail=[]
    for r in reversed(records):
        tail.append(r)
        if t-r['t']>=window-1e-9:break
    tail=tail[::-1]
    if tail[-1]['t']-tail[0]['t']<window-1e-9:return False
    if np.diff([r['t'] for r in tail]).max(initial=0)>.051:return False
    relevant=[spec['object_names'].index(n) for n in ['incoming']+list(spec['target_pair'])]
    for i in relevant:
        p=np.stack([r['positions'][i] for r in tail]);q=np.stack([r['quaternions'][i] for r in tail])
        angle=np.degrees(2*np.arccos(np.clip(np.abs(q@q[0]),0,1)))
        if np.linalg.norm(np.ptp(p,axis=0))>spec['criteria']['stable_position_extent_m']:return False
        if angle.max()>spec['criteria']['stable_rotation_from_start_deg']:return False
        if not all(r['base_on_table'][i] and not r['side_support'][i] and not r['robot_contact'][i] for r in tail):return False
    return all(metrics(r,spec)['compact_ready'] for r in tail)


def progress_value(start,end,stage):
    key={'open':'open_error_m','compact':'compact_error_m','insert':'incoming_distance_m'}.get(stage)
    if key:return float(start[key]-end[key]),True,key
    return 0.,False,'not_yet_registered_for_'+stage


def branch_labels(monitor,spec,start_index,stage,initial_fallen):
    records=monitor.accumulator.records[start_index:]
    start=metrics(records[0],spec);end=metrics(records[-1],spec)
    objective={'open':'gap_ready','compact':'compact_ready','insert':'supported'}.get(stage)
    reached=None
    if objective:
        reached=next((r for r in records if metrics(r,spec)[objective]),None)
    endpoint=metrics(reached,spec) if reached is not None else end
    progress,valid,kind=progress_value(start,endpoint,stage)
    fixed_progress,_,_=progress_value(start,end,stage)
    fallen=monitor.accumulator.ever_fallen.copy()
    new=fallen & ~np.asarray(initial_fallen,bool)
    active=np.ones(len(spec['object_names']),bool);active[0]=stage in ('compact','withdraw')
    risk=bool(np.any(new & active))
    return dict(stage_at_root=stage,progress_kind=kind,progress_m=progress,progress_valid=valid,
        progress_at_2s_m=fixed_progress,progress_endpoint='first_stage_completion_or_2s',
        stage_completed=bool(reached is not None),stage_completion_s=None if reached is None else float(reached['t']-records[0]['t']),
        stage_completion_lost=bool(reached is not None and not end[objective]),
        initial=start,endpoint=end,new_fall_per_object=new.tolist(),ever_fallen=fallen.tolist(),
        prior_fallen=np.asarray(initial_fallen,bool).tolist(),active_mask=active.tolist(),risk=risk,
        useful=bool((valid and progress>=.005) or (reached is not None and not start[objective])),
        stable_at_end=stable_final(records,spec),duration_s=float(records[-1]['t']-records[0]['t']),
        label_version='multistage_native_development_v1',
        other_protection_known=False,unscored_conditions=['keep_in_place_without_registered_tolerance'])
