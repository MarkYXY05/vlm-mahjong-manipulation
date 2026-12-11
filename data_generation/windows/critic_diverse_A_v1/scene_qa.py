import json,sys
from pathlib import Path
import numpy as np
import task_native
from scene import make
from policy_io import SETTLE_ACTION
from withdrawal_roots import put_json
p,ep=map(Path,sys.argv[1:]);source=json.load(open(ep/'pair01/result.json'))['result'];layout=source['layout']
e=dict(family='qa',task='insert',prompt='Place the held mahjong tile upright in the gap between the two standing tiles.',
   faces=['dots4']*3,gap_mm=80,background_xy=[],row_offset_m=0,seed=source['seed'],**{k:layout[k] for k in ('incoming_xy','target_xy','tile_yaw_rad','row_yaw_rad')})
with np.load(ep/'pair01/trajectory.npz') as z:cmd=z['actions'][1:321]
traces=[]
for variant in ('stock','diverse'):
    np.random.seed(e['seed'])
    env,spec=task_native.make_native_task('mahjong_gap_insert_v1',e['seed'],layout) if variant=='stock' else make(e,p)
    try:
        obs=env.reset();states=[env.get_sim_state().copy()]
        for a in cmd:
            env.step(a.tolist());states.append(env.get_sim_state().copy())
        m=env.physical_monitor;traces.append(dict(states=np.stack(states),events=m.summary()['first_event_seconds'],side=np.stack([r['side_support'] for r in m.accumulator.records])))
    finally:env.close()
np.testing.assert_array_equal(traces[0]['states'],traces[1]['states']);np.testing.assert_array_equal(traces[0]['side'],traces[1]['side']);assert traces[0]['events']==traces[1]['events']
put_json(p/'baseline_qa.json',dict(control_states=len(cmd)+1,side_support_samples=len(traces[0]['side']),events=traces[0]['events'],physics_equal=True,visual_appearance_varies=True))
