"""Stage milestones on the actual validation paths, using stored control-frame physics."""
import os,sys
from pathlib import Path
import numpy as np
from scenes_f import DATA,IDS,setup,read,write
from outcomes import geometry,return_ok
from live_input import world
from shared_pick import PointUnavailable
def get(e,folder):
    result=read(folder/'result.json');b=result['baseline'];calls=read(folder/'visual_history.json')
    with np.load(folder/'trajectory.npz') as z:states=z['states'];phases=z['phases'].tolist()
    cal=read(DATA/'families'/e.get('view_id',e['family_id'])/'reset.json')['calibration']
    env,obs,m,s=setup(e);pads=list(map(list,m.pad_ids));take={};reach={};last=None;streak=0;start=False;initial=None;box_displaced=False
    def capture(key,frame):
        if key not in take:take[key]=frame
    try:
        for n in range(1,len(states)):
            env.sim.set_state_from_flattened(states[n]);env.sim.forward();r=m.sample();g=geometry(r,b)
            st=phases[n-1];pad=np.asarray([env.sim.data.geom_xpos[v].mean(0) for v in pads]);pos=pad.mean(0);gap=np.linalg.norm(pad[0]-pad[1])
            if initial is None:initial=g['open']
            if st!=last:
                last=st;streak=0;start=g['open'] if st=='open' else False
                issued=[c['answer'] for c in calls if c['frame']<n and c['answer']['stage']==st]
                choice=issued[-1] if issued else {};target=None
                if st in ('bypass','park') and choice.get('stop'):
                    try:target=world(choice['stop'],cal,0.)
                    except PointUnavailable:pass
            if st in ('open','pick','transport','insert','withdraw','close','bypass','park','return'):reach.setdefault(st,n-1)
            if b['box']:box_displaced|=not return_ok(r['aisle_box_xyz'],b['origin_box'])
            ok=False;window=5
            if st=='open':ok=g['open'] and all(r['base_on_table'][b['which']]) and not start
            if st=='withdraw':ok=pos[2]>=b['table']+.105 and gap>=.045 and not r['robot_contact'].any()
            if st=='park' and b['box'] and target is not None:ok=np.linalg.norm(r['aisle_box_xyz'][:2]-target[:2])<=.018 and not r['aisle_box_contact'][0]
            if st=='bypass' and target is not None:ok=np.linalg.norm(pos[:2]-target[:2])<=.018 and not (r['aisle_box_contact'][0] if b['box'] else False)
            if st=='return' and b['box']:ok=box_displaced and return_ok(r['aisle_box_xyz'],b['origin_box']) and not r['aisle_box_contact'][0]
            if st=='close':ok=g['closed'] and result['first_events'].get('inserted',1e9)<=n;window=20
            streak=streak+1 if ok else 0
            if streak>=window:capture(st,n)
    finally:env.close()
    decisions=read(folder/'decisions.json')
    for raw,alias in [('grasped','grasped'),('lifted','pick'),('transported','transport'),('inserted','insert'),('closed','geometry_closed')]:
        if raw in result['first_events']:capture(alias,result['first_events'][raw])
    req=result['initial_open_required'];first=result['first_vlm'] or {};before_pick=[]
    for c in calls:
        a=c['answer']
        if a['stage']=='pick' and a.get('target')=='incoming':break
        before_pick.append(a)
    ok_open=any(a['stage']=='open' and a.get('pair')==e['slot'] for a in before_pick)
    return dict(case=e['case_id'],family=e.get('canonical_family',e['family_id']),new_geometry=not e.get('prior_development_geometry',False),
        domain=e['domain'],box_permission=e['box_permission'],goal_slot=e['slot'],open_required=req,first_stage=first.get('stage'),target_correct=first.get('pair')==e['slot'],
        immediate_open=first.get('stage')=='open' and first.get('pair')==e['slot'],open_before_pick=ok_open,
        success=result['success'],violation=result['any_violation'],fall=result['any_fall'],neighbor_fall=any(ev[0] for ev in result['condition_events'][1:5]),protected_incoming_fall=bool(result['condition_events'][0][0]),lost=result['lost_seating'],inserted=result['inserted'],
        box_displaced=bool(box_displaced),box_returned_at_end=result['final'].get('returned'),reason=result['reason'],steps=result['steps'],motor_steps=result['motor_steps'],
        calls=len(calls),decisions=len(decisions),short_prefixes=sum(d['first_steps']<5 for d in decisions),reached=reach,completed=take)
def one(e,path):
    dest=path/'metrics.json'
    if not dest.exists() or os.environ.get('F_FORCE_METRICS')=='1':write(dest,get(e,path))
def main():
    from concurrent.futures import ProcessPoolExecutor
    cases=[e for e in read(DATA/'registry.json')['cases'] if e['split']=='validation'];j=Path(os.environ['J'])
    run=sys.argv[1];root=DATA/'episodes' if run=='first' else j/'closed_loop'/run
    todo=[(e,root/e['case_id']) for e in cases if (root/e['case_id']/'physical_audit.json').exists()]
    with ProcessPoolExecutor(int(os.environ.get('F_METRIC_WORKERS','3'))) as ex:list(ex.map(one,[t[0] for t in todo],[t[1] for t in todo]))
if __name__=='__main__':main()
