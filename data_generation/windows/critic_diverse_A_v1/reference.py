"""Separate physical feasibility controls. Never include these scripted actions in critic inputs."""
import sys,json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation
from gap_branches import movie_frame
from physical_reference import ReferenceRecorder
from scene import make
from withdrawal_roots import put_json
class Recorder:
    move=ReferenceRecorder.move
    def __init__(self,env,movie):self.env=env;self.movie=movie;self.steps=0
    def step(self,action):
        obs,*_=self.env.step(np.asarray(action).tolist());self.movie.append_data(movie_frame(obs));self.steps+=1
def run(p,key):
    task,width=key.split('-');entries=json.load(open(p/'protocol.json'))['families']
    e=next(v for v in entries if v['task']==task and v['gap_mm']==int(width) and json.load(open(p/'families'/v['family']/'source.json'))['roots'])
    d=p/'references'/key;d.mkdir(parents=True,exist_ok=True)
    env,s=make(e,p)
    try:
        obs=env.reset();m=env.physical_monitor;z=m.table_z;ang=Rotation.from_euler('x',np.pi)
        with imageio.get_writer(str(d/'reference.mp4'),fps=20,codec='libx264',macro_block_size=1) as movie:
            rec=Recorder(env,movie);movie.append_data(movie_frame(obs))
            for _ in range(25):rec.step([0,0,0,0,0,0,-1.])
            start=m.accumulator.records[-1]['positions'][0,:2].copy()
            for name,xy,alt,grip,n,limit in [
                ('above',start,.13,-1,90,.25),('down',start,.025,-1,80,.12),('close',start,.025,1,35,.05),('lift',start,.13,1,65,.15),
                ('carry',s.target_xy,.13,1,95,.2),('lower',s.target_xy,.025,1,100,.08),('open',s.target_xy,.025,-1,35,.03),('clear',s.target_xy,.18,-1,70,.15),('settle',s.target_xy,.18,-1,35,.03)]:
                rec.move(name,np.r_[xy,z+alt],grip,n,ang,limit=limit)
        put_json(d/'result.json',dict(case=key,family=e['family'],from_native_reset=True,scripted_reference=True,steps=rec.steps,physical=m.summary()))
    finally:env.close()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
