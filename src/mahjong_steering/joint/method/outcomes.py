"""Physical labels computed from executed trajectories, independently of visual goal estimates."""
from itertools import product
import numpy as np
from scenes_f import IDS
PRED=("upright","keep_position","keep_order","keep_seated","return_to_origin")
def return_ok(center,origin):
    # Fixed-view/table lateral is world Y; tabletop depth is world X.
    delta=np.abs(np.asarray(center)[..., :2]-np.asarray(origin)[:2])
    return (delta[...,1]<=.012)&(delta[...,0]<=.010)
def xy(r):return np.asarray(r['positions'])[:,:2]
def held_sweep(env,mon,row,spec):
    from scenes_f import DATA,read
    frozen=DATA/'work_order_widths.json'
    if frozen.is_file():
        key='/'.join([str(spec.seed),spec.chosen_slot]+[str(round(spec.layout['slots'][side]['nominal_clear_gap_m']*1000)) for side in ('a','b')])
        if key in read(frozen):return read(frozen)[key]['frozen_width_m']
    slot=spec.slots[spec.chosen_slot];axis=np.array(slot['row_axis_xy'])
    nearest=min(read(DATA/'sweep_calibration.json'),key=lambda e:abs(e['row_yaw']-slot['row_yaw_rad']))
    tile=(row['footprint'][0]-xy(row)[0])@axis
    return max([float(np.ptp(tile))]+[float(np.ptp(np.r_[tile,np.asarray(poly)@axis])) for poly in nearest['gripper_polygons']])
def new_state(env,mon,spec):
    r=mon.accumulator.records[-1];s=spec.slots[spec.chosen_slot]
    inds=[IDS.index(n) for n in s['neighbors']]
    return dict(initial=xy(r).tolist(),which=inds,axis=s['row_axis_xy'],target=spec.target_xy,width=held_sweep(env,mon,r,spec),
        origin_box=r.get('aisle_box_xyz',np.zeros(3)).tolist(),box='aisle_box_xyz' in r,table=float(r['table_z']))
def geometry(r,b):
    g=r['geometry'];i,j=b['which'];pos=xy(r);a=np.array(b['axis']);depth=np.r_[a[1],-a[0]]
    centers=pos[[i,0,j]];adj=np.array(g['incoming_clearances_m'])
    ordered=np.all(np.diff(centers@a)>0);aligned=np.ptp(centers@depth)<=.012
    seated=bool(ordered and np.min(adj)>=-.002 and np.linalg.norm(pos[0]-b['target'])<=.02 and r['base_on_table'][0] and not r['side_support'][0])
    closed=bool(seated and aligned and np.max(adj)<=.009 and np.all(r['base_on_table'][[i,0,j]]) and not r['robot_contact'][[i,0,j]].any())
    return dict(gap=g['clear_gap_m'],required=b['width'],open=g['clear_gap_m']>=b['width'],adjacent=adj.tolist(),closed=closed,seated=seated,ordered=bool(ordered),aligned=bool(aligned))
def conditions(r,b,stage,inserted,permit,box_mode):
    n=5+int(b['box']);active=np.zeros((n,len(PRED)),bool);events=np.zeros_like(active);pos=xy(r);initial=np.array(b['initial']);i,j=b['which']
    active[1:5,0]=True;active[0,0]=inserted
    for n0 in (1,2,3,4):
        if n0 not in (i,j):active[n0,1]=True
    events[:5,1]=np.linalg.norm(pos-initial,axis=1)>.012
    active[[i,j],2]=True; axis=np.array(b['axis']);events[[i,j],2]=pos[i]@axis>=pos[j]@axis
    other=[k for k in range(1,5) if k not in (i,j)];active[other,2]=True
    otherax=np.asarray(initial[other[1]]-initial[other[0]]);events[other,2]=pos[other[0]]@otherax>=pos[other[1]]@otherax
    active[0,3]=inserted
    if inserted:
        g=geometry(r,b);events[0,3]=not g['seated'];events[[i,j],2]|=not g['ordered']
    if b['box']:
        active[5,1]=box_mode=="fixed";delta=np.abs(r['aisle_box_xyz'][:2]-b['origin_box'][:2])
        events[5,1]=not return_ok(r['aisle_box_xyz'],b['origin_box'])
    return active,events
def error(r,b,stage,pad,stage_point=None):
    g=r['geometry'];p=r['positions'][0];t=np.r_[b['target'],b['table']+.020]
    if stage=='open':return max(0.,b['width']-g['clear_gap_m'])
    if stage=='close':return float(np.maximum(0.,np.array(g['incoming_clearances_m'])-.009).sum())
    if stage=='pick':return float(np.linalg.norm(np.asarray(pad)-(p+[0,0,.015])))
    if stage in ('insert','transport'):return float(np.linalg.norm(p-t))
    if stage=='withdraw':
        # Height above the tallest involved standing tile and full measured pad separation.
        return float(max(0.,b['table']+.105-pad[2]))
    if stage=='return' and b['box']:return float(np.linalg.norm(r['aisle_box_xyz'][:2]-b['origin_box'][:2]))
    if stage=='park' and b['box'] and stage_point is not None:return float(np.linalg.norm(r['aisle_box_xyz'][:2]-stage_point[:2]))
    if stage=='bypass' and stage_point is not None:return float(np.linalg.norm(np.asarray(pad)[:2]-stage_point[:2]))
    return None
