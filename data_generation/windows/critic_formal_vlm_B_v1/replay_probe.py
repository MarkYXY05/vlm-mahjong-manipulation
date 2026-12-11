import json,sys,time
import numpy as np
from pathlib import Path
from scene import make
from native_sensor import sensor
from signature import fingerprint
from replay_rgb import cached_cameras,restore_cameras
from withdrawal_roots import put_json
p=Path(sys.argv[1]);fam=sys.argv[2];window=sys.argv[3];e=next(e for e in json.loads((p/'protocol.json').read_text())['families'] if e['family']==fam)
d=p/'families'/fam;g=d/window;src=json.loads((d/'source.json').read_text());r=src['roots'][window];frame=r['frame'];out={}
with np.load(d/'source_controls.npz') as z:states=z['states'][:frame+1];controls=z['actions'][:frame]
for fast in [True,False]:
    env,spec=make(e,p);start=time.monotonic()
    try:
        obs=env.reset();m=env.physical_monitor;old=cached_cameras(env,obs) if fast else None
        with np.load(g/'observation.npz') as z:
            for i in range(frame+1):
                np.testing.assert_array_equal(states[i],env.get_sim_state())
                if fast and i==frame-10:restore_cameras(env,old)
                if i in src['force_observation_frames']:obs=env.env._get_observations(force_update=True)
                if i in (frame-5,frame):
                    for k,v in sensor(obs,env,r['prompt']).items():np.testing.assert_array_equal(v,z[k][int(i==frame)])
                if i<frame:obs,*_=env.step(controls[i].tolist())
        got=fingerprint(env,m);assert got==json.loads((g/'root.json').read_text())['fingerprint']
        out[str(fast)]=dict(seconds=time.monotonic()-start,fingerprint=got,checked_states=frame+1)
    finally:env.close()
put_json(p/('replay_probe_'+fam+'_'+window+'.json'),out);print(out)
