"""Sequential task entry point. Stage rewards use the same physical criteria as the exported critic labels."""
from collections import deque
import numpy as np
from row_scene import make
from metrics import axial,qualified,measure

class RowTask:
    def __init__(self,layout,output,max_steps=1200):
        self.layout=layout;self.env,self.spec=make(layout,output);self.max_steps=max_steps
    def reset(self):
        obs=self.env.reset();self.stage="open";self.steps=0;self.events={};self.rows=deque(maxlen=20)
        self.monitor=self.env.physical_monitor
        self.reference=axial(self.monitor.accumulator.records[-1],self.layout)
        self.stage_baseline=self.monitor.accumulator.ever_fallen[:3].copy()
        return obs
    def step(self,action):
        obs,_,_,info=self.env.step(np.asarray(action).tolist());self.steps+=1
        m=self.monitor;row=m.accumulator.records[-1];self.rows.append(row);geometry=None
        if self.stage in ("open","close"):
            geometry=measure(row,self.layout,self.reference,self.stage)
            mask=np.array([self.stage=="close",True,True])
            falls=m.accumulator.ever_fallen[:3]&~self.stage_baseline
            if qualified(list(self.rows),self.layout,self.reference,self.stage,falls[mask]) and not m.accumulator.ever_fallen[1:3].any():
                self.events[self.stage]=self.steps
                self.stage="insert" if self.stage=="open" else "complete"
                self.rows.clear()
        elif self.stage=="insert" and m.summary()["success"]:
            self.events["insert"]=self.steps;self.stage="close";self.rows.clear()
            self.reference=axial(row,self.layout);self.stage_baseline=m.accumulator.ever_fallen[:3].copy()
        success=self.stage=="complete";timeout=self.steps>=self.max_steps
        return obs,float(success),bool(success or timeout),dict(info,stage=self.stage,events=dict(self.events),success=success,
             time_limit=bool(timeout and not success),geometry=geometry,ever_fallen=m.accumulator.ever_fallen[:3].tolist())
    def close(self):self.env.close()
