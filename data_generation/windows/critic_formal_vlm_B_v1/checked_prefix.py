"""Reuse reference monitoring only while every MuJoCo integration-state byte is verified."""
import copy,hashlib
import mujoco
import numpy as np

def digest(m):
    model=m.env.sim.model._model
    mujoco.mj_getState(model,m.env.sim.data._data,m.audit_state,mujoco.mjtState.mjSTATE_INTEGRATION)
    return hashlib.blake2b(m.audit_state.tobytes(),digest_size=16).digest()

class VerifiedPrefix:
    def __init__(self):
        self.hashes=[];self.state=None;self.log_digest=None
    def begin(self,m):
        self.reference=self.state is None
        self.original=m.update
        if self.reference:
            self.hashes=[digest(m)]
            def record(*args,**kw):
                result=self.original(*args,**kw);self.hashes.append(digest(m));return result
            m.update=record
        else:
            self.count=0
            assert digest(m)==self.hashes[0]
            def verify(*args,**kw):
                self.count+=1
                if digest(m)!=self.hashes[self.count]:raise AssertionError(('reset replay differs at 500 Hz substep',self.count))
            m.update=verify
    def finish(self,m):
        m.update=self.original
        a=m.accumulator
        if self.reference:
            self.state={k:copy.deepcopy(v) for k,v in vars(a).items() if k not in ('spec','records')}
            self.records=list(a.records)
            self.log_digest=hashlib.sha256(b''.join(self.hashes)).hexdigest()
            assert len(self.hashes)==len(self.records)
        else:
            assert self.count+1==len(self.hashes)
            for k,v in self.state.items():setattr(a,k,copy.deepcopy(v))
            a.records=self.records.copy()
        self.original=None
        return self.log_digest,len(self.hashes)
