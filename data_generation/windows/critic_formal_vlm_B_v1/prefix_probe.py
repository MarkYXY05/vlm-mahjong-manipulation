from pathlib import Path
import sys,json,time
import numpy as np
from scene import make
from signature import fingerprint
from native_sensor import sensor
from checked_prefix import VerifiedPrefix
from replay_rgb import cached_cameras,restore_cameras
from withdrawal_roots import put_json
p=Path(sys.argv[1]);family=sys.argv[2];w=sys.argv[3];e=next(v for v in json.loads((p/'protocol.json').read_text())['families'] if v['family']==family)
d=p/'families'/family;g=d/w;src=json.loads((d/'source.json').read_text());r=src['roots'][w];n=r['frame']
with np.load(d/'source_controls.npz') as z:a=z['actions'][:n];states=z['states'][:n+1]
with np.load(g/'c0/actions.npz') as z:suffix=z['applied'][:8]
with np.load(g/'c0/physics.npz') as z:ref={k:z[k][:1+len(suffix)*25] for k in z.files}
v=VerifiedPrefix();stats=[]
for attempt in range(2):
    env,spec=make(e,p);t=time.monotonic()
    try:
        obs=env.reset();m=env.physical_monitor;v.begin(m);saved=cached_cameras(env,obs)
        with np.load(g/'observation.npz') as ob:
            for i in range(n+1):
                np.testing.assert_array_equal(env.get_sim_state(),states[i])
                if i==n-10:restore_cameras(env,saved)
                if i in src['force_observation_frames']:obs=env.env._get_observations(force_update=True)
                if i in (n-5,n):
                    for k,val in sensor(obs,env,r['prompt']).items():np.testing.assert_array_equal(val,ob[k][int(i==n)])
                if i<n:obs,*_=env.step(a[i].tolist())
        dg,count=v.finish(m);stamp=fingerprint(env,m);assert stamp==json.loads((g/'root.json').read_text())['fingerprint'];dt=time.monotonic()-t
        idx=len(m.accumulator.records)-1
        for a0 in suffix:obs,*_=env.step(a0.tolist())
        rr=m.accumulator.records[idx:]
        for k,z in ref.items():np.testing.assert_array_equal(np.stack([x[k] for x in rr]),z)
        stats.append(dict(seconds=dt,matched_integration_states=count,prefix_hash=dg,root_fingerprint=stamp,matched_native_suffix_samples=len(rr),independent_monitor=(attempt==0)))
    finally:env.close()
put_json(p/('prefix_probe_'+family+'_'+w+'.json'),stats);print(stats)
