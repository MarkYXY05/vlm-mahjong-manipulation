"""Capture and admit paired native reset states; action proposals, labels and policy scores are never queried."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from new_orders import ROOT, create, plan_offsets
from outcomes import new_state
from pick_admission import row_geometry
from policy_io import SETTLE_ACTION
from scenes_f import IDS, setup

class Ineligible(Exception):
    pass

def capture(case):
    env, obs, monitor, spec = setup(case)
    try:
        for _ in range(10):
            obs,*_ = env.step(SETTLE_ACTION.tolist())
        state=env.get_sim_state().copy()
        r=monitor.accumulator.records[-1]
        footprints=r['footprint']
        if not all(r['base_on_table']) or np.any(r['tilt_deg']>3):
            raise Ineligible('unsettled reset')
        # Check every actual pair, including background tiles, against isolated pickup.
        relevant={n:footprints[i] for i,n in enumerate(IDS)}
        local=np.array([[-.010,-.015],[.010,-.015],[.010,.015],[-.010,.015]])
        for n,body in zip(case['layout']['background_tiles'],monitor.background_bodies):
            mat=env.sim.data.body_xmat[body].reshape(3,3)
            relevant[n]=local@mat[:2,:2].T+env.sim.data.body_xpos[body,:2]
        from scipy.spatial import ConvexHull
        def separation(left, right):
            axes = np.vstack([ConvexHull(np.unique(poly, axis=0)).equations[:, :2] for poly in (left, right)])
            a, b = left @ axes.T, right @ axes.T
            return max(float(np.maximum(a.min(0)-b.max(0), b.min(0)-a.max(0)).max()), 0.)
        near_distance=min(separation(relevant['incoming'],p) for n,p in relevant.items() if n!='incoming')
        if 'aisle_box_xyz' in r:
            footprint=np.array([[-.009,-.009],[.009,-.009],[.009,.009],[-.009,.009]])+r['aisle_box_xyz'][:2]
            near_distance=min(near_distance,separation(relevant['incoming'],footprint))
        side_rows=[]
        for side,row in case['layout']['slots'].items():
            flanks=row['neighbors']
            side_rows.append(row_geometry([relevant[n] for n in ['incoming']+flanks],row['row_axis_xy'])['bracketed'])
        if near_distance<.065 or any(side_rows):raise Ineligible('insufficient isolated pickup clearance')
        b=new_state(env,monitor,spec);gap=float(r['geometry']['clear_gap_m'])
        if gap<b['width']+.002:raise Ineligible('opening would need an uncertified ingress')
        if len(monitor.background_bodies) and np.min(r['background_up'])<.99:raise Ineligible('background not upright')
        # The target row of a tidy order must admit centered seating without a mandatory side push.
        selected=case['layout']['slots'][case['slot']];depth=abs(selected.get('normal_stagger_m',0))*2
        centered_gap=(gap-float(r['geometry']['incoming_row_extent_m']))/2
        if case['end_condition']=='tidy_withdraw' and (centered_gap>.009 or centered_gap<0 or depth>.012):
            raise Ineligible('tidy endpoint cannot be obtained by centered seating')
        return (state,obs['agentview_image'][::-1,::-1].copy(),obs['robot0_eye_in_hand_image'][::-1,::-1].copy(),
                dict(gap_m=gap,calibrated_held_width_m=float(b['width']),pickup_separating_axis_margin_m=float(near_distance),
                     centered_side_gap_m=centered_gap,depth_stagger_m=depth,flanked_pick=False,opening_required=False,
                     upright=True,background_bodies=len(monitor.background_bodies),sensor_time_s=float(r['t'])))
    finally:env.close()

def build(job):
    split,idx,options=job
    rejected=[]
    for offset in options:
        cases=create(split,idx,offset)
        try: values=[capture(c) for c in cases]
        except (Ineligible,ValueError) as e:
            rejected.append(dict(seed=cases[0]['seed'],reason=str(e)));continue
        if not np.allclose(values[0][0],values[1][0],rtol=0,atol=1e-12) or any(not np.array_equal(values[0][i],values[1][i]) for i in (1,2)):
            raise RuntimeError('Paired orders must have identical physical state and camera images: '+cases[0]['family_id'])
        directory=ROOT/'evaluation/fixtures'/split/cases[0]['family_id'];directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/'reset.npz',state=values[0][0],fixed_rgb=values[0][1],wrist_rgb=values[0][2])
        for case,value in zip(cases,values):
            case['preflight']=value[3];case['reset']=str((directory/'reset.npz').relative_to(ROOT))
        (directory/'orders.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
        return dict(family=cases[0]['family_id'],seed=cases[0]['seed'],rejected=rejected)
    raise RuntimeError('No admissible reset for '+str(job)+': '+str(rejected[-1]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--count',type=int,default=36);p.add_argument('--split',choices=['validation','test','both'],default='both');a=p.parse_args()
    plan=plan_offsets()
    (ROOT/'evaluation/seed_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    jobs=[(s,i,plan[create(s,i)[0]['family_id']]['approved_offsets']) for s in (('validation','test') if a.split=='both' else [a.split]) for i in range(a.count)]
    with ProcessPoolExecutor(a.workers) as pool:
        results=[]
        for result in pool.map(build,jobs):results.append(result);print(result['family'],len(result['rejected']),flush=True)
    out=ROOT/'evaluation'/('admission_'+a.split+'.json')
    out.write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
