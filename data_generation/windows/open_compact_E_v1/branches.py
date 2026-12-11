"""Natural and controlled physical counterfactuals from verified source replays."""
import copy,json,os,sys
from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from layouts import P
from row_scene import make
from metrics import measure,qualified
from source import write
from interfaces import movie_frame
from native_sensor import sensor
from replay_rgb import cached_cameras,restore_cameras
from policy_io import ActorClient,prepare_observation,sample_seed

def read(f):return json.loads(f.read_text())
class Prefix:
    """Reuse monitor records only after exact, bytewise matches at every native substep."""
    def __init__(self):self.records=None;self.frames=[]
    def start(self,m):
        orig=m.update;self.count=0;self.orig=orig
        def state():
            mujoco.mj_getState(m.env.sim.model._model,m.env.sim.data._data,m.audit_state,mujoco.mjtState.mjSTATE_INTEGRATION)
            return m.audit_state.tobytes()
        ref=self.records is None
        def check():
            raw=state()
            if ref:self.frames.append(raw)
            else:assert raw==self.frames[self.count],self.count
            self.count+=1
        check()
        def step(*a,**kw):
            if ref:orig(*a,**kw)
            check()
        m.update=step
    def finish(self,m):
        m.update=self.orig;self.orig=None
        if self.records is None:
            acc=m.accumulator;self.records=list(acc.records)
            self.memory={k:copy.deepcopy(v) for k,v in vars(acc).items() if k not in ("records","spec")}
        else:
            assert self.count==len(self.frames)
            for k,v in self.memory.items():setattr(m.accumulator,k,copy.deepcopy(v))
            m.accumulator.records=self.records.copy()
        assert len(m.accumulator.records)==self.count

def controlled_set(ref,e,stage):
    choices=np.repeat(ref[:5][None],4,axis=0)
    theta=e["row_yaw_rad"];axis=np.array([-np.sin(theta),np.cos(theta)])
    sign=1 if stage=="open" else -1
    choices[1,:,:3]=0.;choices[1,:,6]=-1.  # let go before the slide
    choices[2,:,:2]=-sign*.38*axis           # move away from the desired side
    choices[3,:,:2]=.62*np.array([np.cos(theta),np.sin(theta)])
    choices[3,:,3:6]=[.72,0.,0.]             # lateral pull with wrist rotation
    assert len({x.tobytes() for x in choices})==4
    return choices
def replay(p,e,key,source,archive,proof,original):
    stage=key.split("_")[0]
    env,_=make(e,p);obs=env.reset();m=env.physical_monitor
    root=source["roots"][key];n=root["frame"];proof.start(m)
    early=cached_cameras(env,obs)
    for j in range(n+1):
        if j==n-10:restore_cameras(env,early)
        np.testing.assert_array_equal(env.get_sim_state(),archive["states"][j])
        if j in (n-5,n):
            x=sensor(obs,env,root["prompt"])
            for k,v in x.items():np.testing.assert_array_equal(v,original[k][int(j==n)])
        if j<n:obs,*_=env.step(archive["actions"][j].tolist())
    proof.finish(m)
    assert m.accumulator.ever_fallen[:3].tolist()==root["ever_fallen"]
    assert measure(m.accumulator.records[-1],e,root["reference_axial_m"],stage)==root["initial"]
    return env,obs,m
def run(p,e,key):
    stage=key.split("_")[0];side="left" if key.endswith("_left") else "right"
    folder=p/"families"/e["family"];source=read(folder/"source.json")
    if side=="left":source["roots"].update(read(folder/"source_first.json")["roots"])
    if key not in source["roots"]:return
    root=source["roots"][key];n=root["frame"];g=folder/key;ref=root["reference_axial_m"]
    if stage=="close":assert source["checks"]["insertion"]["success"] and source["checks"]["insertion"]["frame"]<n
    with np.load(folder/"source.npz") as data:archive={k:data[k] for k in ("actions","states")}
    with np.load(g/"observation.npz") as data:original={k:data[k] for k in data.files}
    suffix=archive["actions"][n:n+40]
    if len(suffix)<5:raise ValueError("Missing controlled first-five reference")
    if len(suffix)<40:suffix=np.vstack([suffix,np.tile([0,0,0,0,0,0,-1],(40-len(suffix),1))])
    ctrl=controlled_set(suffix,e,stage)
    actor=ActorClient("ws://127.0.0.1:8036");proof=Prefix();offset=121000 if stage=="open" else 122000
    if side=="left":offset+=10000
    try:
        for kind in (("natural",) if side=="left" else ("natural","controlled")):
            group=g/kind;group.mkdir(exist_ok=True)
            for k in range(4):
                dest=group/f"c{k}"
                if (dest/"result.json").is_file():continue
                tmp=group/f".pending-c{k}";tmp.mkdir(exist_ok=True)
                env,obs,m=replay(p,e,key,source,archive,proof,original)
                try:
                    if not (group/"proposals.npz").is_file():
                        seeds=[sample_seed(e["seed"],offset+(0 if kind=="natural" else 100),i+1) for i in range(4)]
                        if kind=="natural":
                            out=[actor.infer(prepare_observation(obs,root["prompt"]),s) for s in seeds]
                            arr=np.stack([z[0] for z in out]);np.savez_compressed(group/"proposals.npz",chunks=arr,noise=np.stack([z[1] for z in out]),seeds=seeds)
                        else:np.savez_compressed(group/"proposals.npz",chunks=ctrl,seeds=seeds)
                    with np.load(group/"proposals.npz") as z:first=z["chunks"][k].copy();seed0=int(z["seeds"][k])
                    acts=[];chunks=[];seeds=[];rows=[m.accumulator.records[-1]]
                    start=len(m.accumulator.records)-1;f0=m.accumulator.ever_fallen[:3].copy()
                    if stage=="close" and f0[0]:raise ValueError("Close root has historical center fall; needs stage-relative relatching")
                    active=[False,True,True] if stage=="open" else [True,True,True]
                    labels={};history=[];ever=False
                    with imageio.get_writer(str(tmp/"dual.mp4"),fps=20,codec="libx264",macro_block_size=1) as mov:
                        mov.append_data(movie_frame(obs))
                        for j in range(8):
                            seed=sample_seed(e["seed"],offset+j,0) if j else seed0
                            if j==0:arr=first
                            elif kind=="natural":arr=actor.infer(prepare_observation(obs,root["prompt"]),seed)[0]
                            else:arr=suffix[5*j:5*j+5]
                            seeds.append(seed if kind=="natural" else -1);chunks.append(arr[:5].copy())
                            for a in arr[:5]:
                                obs,*_=env.step(a.tolist());acts.append(a.copy());mov.append_data(movie_frame(obs))
                                row=m.accumulator.records[-1];rows.append(row)
                                fall=(m.accumulator.ever_fallen[:3]&~f0);risk=bool(fall[np.array(active)].any())
                                geo=measure(row,e,ref,stage);ok=qualified(rows,e,ref,stage,fall[np.array(active)])
                                ever=ever or ok;history.append([geo["error_m"],int(geo["instant"]),int(ok),int(risk)])
                                t=len(acts)
                                if t in (5,40):
                                    progress=root["initial"]["error_m"]-geo["error_m"]
                                    labels[str(t)]=dict(progress_m=float(progress),stage_success=bool(ok),ever_stage_success=bool(ever),useful=bool(ok or progress>=.005),
                                        violation=fall.tolist(),any_active_fall=risk,geometry=geo)
                    trace=m.accumulator.records[start:];keys=("t","positions","quaternions","footprint","side_support","base_on_table","tilt_deg","robot_contact","tile_contact")
                    np.savez_compressed(tmp/"physics.npz",**{a:np.stack([r[a] for r in trace]) for a in keys})
                    np.savez_compressed(tmp/"actions.npz",applied=acts,chunks=chunks,seeds=seeds,metrics=history)
                    if kind=="controlled" and k==0:
                        np.testing.assert_array_equal(np.asarray(acts),suffix)
                        if n+40<len(archive["states"]):np.testing.assert_array_equal(archive["states"][n+40],env.get_sim_state())
                    write(tmp/"result.json",dict(family=e["family"],split=e.get("split","pilot"),stage=stage,side=side,root_frame=n,kind=kind,candidate=k,
                        seed=seed0 if kind=="natural" else None,controlled_variant=None if kind=="natural" else ["teacher","early_release","wrong_direction","lateral_twist"][k],
                        active_mask=active,matched_reset_states=n+1,matched_history_frames=[n-5,n],verified_prefix_substeps=proof.count,
                        steps=len(acts),first_steps=len(acts[:5]),short_prefix=len(acts)<5,labels=labels))
                    tmp.rename(dest)
                finally:env.close()
            print(e["family"],stage,kind,"K4",flush=True)
    finally:actor.close()
if __name__=="__main__":
    import fcntl
    p=P;cases=read(p/"protocol.json")["families"];e=next(e for e in cases if e["family"]==sys.argv[1]);stage=sys.argv[2]
    locks=p/"locks";locks.mkdir(exist_ok=True)
    with (locks/(e["family"]+"-"+stage+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX);run(p,e,stage)
