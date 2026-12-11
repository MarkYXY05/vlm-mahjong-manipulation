"""Recover the first neighbor's manipulation decision from the same real source episode."""
import json,sys
from pathlib import Path
import numpy as np
from layouts import P,OPEN,CLOSE
from row_scene import make
from source import write
from metrics import measure,axial
from native_sensor import sensor
from replay_rgb import cached_cameras,restore_cameras

def prepare(p,e):
    f=p/"families"/e["family"];meta=f/"source_first.json"
    if meta.is_file():return
    source=json.loads((f/"source.json").read_text());roots={};queries=[]
    with np.load(f/"source.npz") as z:
        phases=z["phases"];actions=z["actions"];states=z["states"];positions=z["positions"]
    obs_at={}
    for stage,prompt in (("open",OPEN),("close",CLOSE)):
        frames=np.flatnonzero(phases==stage+"_slide_-1")
        if not len(frames):continue
        if stage=="close" and not source["checks"].get("insertion",{}).get("success"):continue
        n=int(frames[0]);key=stage+"_left";g=f/key;g.mkdir(exist_ok=True)
        # For the post-insertion root the last clear view of both neighbors is
        # acquired while the arm holds the incoming tile back in the pickup area.
        before=12 if stage=="open" else int(np.flatnonzero(phases=="transport_insert")[0])
        original=12 if stage=="open" else source["checks"]["insertion"]["frame"]
        reference=axial({"positions":positions[original]},e)
        queries.append((stage,key,g,n,before,reference,prompt))
        obs_at[n-5]=obs_at[n]=obs_at[before]=None
    if queries:
        env,_=make(e,p)
        try:
            obs=env.reset();m=env.physical_monitor
            chosen=set(obs_at); required={i for q in chosen for i in range(max(0,q-3),q+1)}
            early=None
            for j in range(max(chosen)+1):
                np.testing.assert_array_equal(states[j],env.get_sim_state())
                if j in required and early is not None:restore_cameras(env,early);early=None
                if j not in required and early is None:early=cached_cameras(env,obs)
                if j in chosen:obs_at[j]=sensor(obs,env,OPEN)
                for st,key,g,n,before,reference,prompt in queries:
                    if n==j:
                        assert not m.accumulator.ever_fallen[1:3].any()
                        roots[key]=dict(frame=n,t_s=n/20,prompt=prompt,reference_axial_m=reference.tolist(),
                            ever_fallen=m.accumulator.ever_fallen[:3].tolist(),initial=measure(m.accumulator.records[-1],e,reference,st))
                        assert not roots[key]["initial"]["instant"]
                if j<max(chosen):obs,*_=env.step(actions[j].tolist())
            for stage,key,g,n,before,reference,prompt in queries:
                np.savez_compressed(g/"overview.npz",**obs_at[before],frame=before)
                np.savez_compressed(g/"observation.npz",**{k:np.stack([obs_at[n-5][k],obs_at[n][k]]) for k in obs_at[n]},history_frames=[n-5,n])
        finally:env.close()
    write(meta,dict(roots=roots))
if __name__=="__main__":
    es=json.loads((P/"protocol.json").read_text())["families"]
    import fcntl
    family=sys.argv[1]
    lock=P/"locks";lock.mkdir(exist_ok=True)
    with (lock/(family+"-prepare-first.lock")).open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        prepare(P,next(e for e in es if e["family"]==family))
