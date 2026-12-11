import hashlib,mujoco,numpy as np
from replay_root import _memory
def fingerprint(env,m):
    class Monitor:
        def summary(self):return m.summary()
        def snapshot(self):
            a=m.accumulator
            return dict(n=len(a.records),side=np.nan_to_num(a.side_start,nan=-1),grasp=a.grasp_start,fallen=a.ever_fallen,events=a.events)
    x=_memory(env,Monitor());model=env.sim.model._model
    st=mujoco.mjtState.mjSTATE_INTEGRATION;v=np.empty(mujoco.mj_stateSize(model,st));mujoco.mj_getState(model,env.sim.data._data,v,st);x['integration']=v
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,dict):
            for k in sorted(v):h.update(str(k).encode()+b'\0');visit(v[k])
        elif isinstance(v,(list,tuple)):
            for g in v:visit(g)
        elif isinstance(v,np.ndarray):h.update(str((v.shape,v.dtype)).encode()+np.ascontiguousarray(v).tobytes())
        else:h.update(repr(v).encode()+b'\0')
    visit(x);return h.hexdigest()
