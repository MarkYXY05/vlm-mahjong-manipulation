"""Verify the early native source archives and recover the full observed physics log."""
import json,sys
from pathlib import Path
import numpy as np
from scene import make
p=Path(sys.argv[1]);es=json.loads((p/'protocol.json').read_text())['families']
for e in es:
    d=p/'families'/e['family'];f=d/'source.json'
    if not f.is_file() or (d/'source_physics.npz').exists():continue
    s=json.loads(f.read_text());env,spec=make(e,p)
    try:
        env.reset();m=env.physical_monitor
        with np.load(d/'source_controls.npz') as z:a=z['actions'];states=z['states']
        for i,state in enumerate(states):
            np.testing.assert_array_equal(env.get_sim_state(),state)
            if i in s['force_observation_frames']:env.env._get_observations(force_update=True)
            if i<len(a):env.step(a[i].tolist())
        rows=m.accumulator.records;np.savez_compressed(d/'source_physics.npz',**{k:np.stack([r[k] for r in rows]) for k in ('t','physics','side_support','robot_contact','tile_contact')})
        print(e['family'],len(rows),'reconstructed against every recorded source control state',flush=True)
    finally:env.close()
