"""Kinematic reference for a side push before policy takeover and for retrospective measurements."""
import numpy as np
from shared_pick import RobotApproach
def working_face(sim,pads,direction):
    # Select the exposed center of the fingerpad face leading along the requested horizontal motion.
    vals=[]
    for side,ids in enumerate(pads):
        for gid in ids:
            center=sim.data.geom_xpos[gid];axes=sim.data.geom_xmat[gid].reshape(3,3)
            local=axes.T@direction;axis=int(np.argmax(np.abs(local)))
            face=center+np.sign(local[axis])*sim.model.geom_size[gid,axis]*axes[:,axis]
            vals.append((float(face@direction),side,face.copy()))
    _,side,pos=max(vals,key=lambda item:item[0]);return pos,side
class PushApproach(RobotApproach):
    def __init__(self,robot,sim,target,cfg,direction):
        self.direction=direction
        super().__init__(robot,sim,target,cfg)
    def pad_pose(self):
        _,separation=super().pad_pose()
        return working_face(self.sim,self.pads,self.direction)[0],separation
def visual_direction(choice,cal):
    from live_input import world
    p=choice.get('contact');a=choice.get('arrow')
    if p is None or a is None:return None
    u=world(p,cal,.020);v=world(np.clip(np.array(p)+np.array(a),0,767),cal,.020)
    xy=v[:2]-u[:2];length=np.linalg.norm(xy)
    return np.r_[xy/length,0.] if length>1e-6 else None
