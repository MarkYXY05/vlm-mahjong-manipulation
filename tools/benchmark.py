"""List an evaluation cohort, verify its native reset, or execute one ordered case."""
import argparse
import json
import os
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ARMS=('first','legacy_risk','small_zero','small_risk','dual_zero','dual_risk')
def manifest(split):
    stream=ROOT/'evaluation'/(split+'.jsonl')
    return [json.loads(line) for line in stream.read_text().splitlines()]
def resolve_entry(split,case):
    row=next((r for r in manifest(split) if r['tier']=='primary' and r['case_id']==case),None)
    if row is None:raise ValueError('No primary native case with that ID in '+split)
    pair=json.loads((ROOT/row['source']).read_text())
    return pair,next(e for e in pair if e['case_id']==case)
def reset_packet(pair,case,send):
    import numpy as np
    from scenes_f import DATA,setup,write
    from shared_pick import camera_calibration
    from policy_io import SETTLE_ACTION
    from visual import packet,packet_id
    env,obs,mon,s=setup(case)
    try:
        for _ in range(10):obs,*_=env.step(SETTLE_ACTION.tolist())
        with np.load(ROOT/case['reset'],allow_pickle=False) as z:
            np.testing.assert_allclose(env.get_sim_state(),z['state'],rtol=0,atol=1e-12)
            for key,cam in [('fixed_rgb','agentview_image'),('wrist_rgb','robot0_eye_in_hand_image')]:np.testing.assert_array_equal(obs[cam][::-1,::-1],z[key])
        if not send:return None
        orders=pair[::-1] if case['seed']%3 else pair
        folder=packet(packet_id(case['family_id']),env,obs,[c['language'] for c in orders],[])
        write(DATA/'families'/case['family_id']/'reset.json',dict(packet=folder.name,cases=[c['case_id'] for c in orders],calibration=camera_calibration(env),frame=10))
        return folder
    finally:env.close()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['list','check-reset','run']);parser.add_argument('--split',required=True,choices=['development','validation','test'])
    parser.add_argument('--case');parser.add_argument('--arm',choices=ARMS,default='first');parser.add_argument('--all-cohorts',action='store_true');args=parser.parse_args()
    if args.action=='list':
        for r in manifest(args.split):
            if args.all_cohorts or r['tier']=='primary':print(r['id'],r['family_group'],r['tier'])
        return
    if not args.case:parser.error('--case is required')
    pair,case=resolve_entry(args.split,args.case)
    if args.action=='check-reset':
        reset_packet(pair,case,False);print(case['case_id'],'reset and both RGB frames match');return
    from episode import run
    out=Path(os.environ['RUN_ROOT'])/'rollouts'/args.split/args.arm
    folder=reset_packet(pair,case,True)
    print('Observer request',folder,flush=True)
    while not (folder/'response.json').exists():time.sleep(.5)
    run(case,args.arm,out)
if __name__=='__main__':main()
