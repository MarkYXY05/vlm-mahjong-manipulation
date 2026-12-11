"""Prepare reached row states through native robot actions and archive their exact action histories."""
from collections import deque
import json, os, sys
from pathlib import Path
from scipy.spatial.transform import Rotation
import imageio.v2 as imageio
import numpy as np
from interfaces import movie_frame, obtain
from shared_pick import RobotApproach,ApproachConfig,camera_calibration,pixel_at_top,PointUnavailable
from native_sensor import sensor
from layouts import P,OPEN,CLOSE,layout
from row_scene import make
from metrics import axial,measure,qualified
from policy_io import SETTLE_ACTION

def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
class Unreached(Exception):pass
class Source:
    def __init__(self,p,e,pilot=False):
        self.p=p;self.e=e;self.pilot=pilot;self.f=p/"families"/e["family"];self.f.mkdir(exist_ok=True)
        self.env,self.spec=make(e,p);self.obs=self.env.reset();self.mon=self.env.physical_monitor
        self.robot=RobotApproach(self.env.robots[0],self.env.sim,[0,0,1.],ApproachConfig())
        self.orientation=Rotation.from_rotvec([0,0,-np.pi/2+e["row_yaw_rad"]]).as_matrix() @ self.env.sim.data.site_xmat[self.env.robots[0].eef_site_id].reshape(3,3).copy()
        self.z=self.mon.table_z;self.axis=np.array([-np.sin(e["row_yaw_rad"]),np.cos(e["row_yaw_rad"])])
        self.center=np.array(e["target_xy"]);self.roots={};self.checks={};self.history=deque(maxlen=6)
        self.a=[];self.phases=[];self.controls=[];self.states=[];self.rows=[];self.phase="reset";self.points={}
        self.movie=imageio.get_writer(str(self.f/"source.mp4"),fps=20,codec="libx264",macro_block_size=1)
        self.record()
    def record(self):
        self.states.append(self.env.get_sim_state().copy());self.rows.append(self.mon.accumulator.records[-1])
        self.history.append(sensor(self.obs,self.env,OPEN));self.movie.append_data(movie_frame(self.obs))
    def step(self,action):
        self.obs,*_=self.env.step(action.tolist());self.a.append(action.copy());self.phases.append(self.phase);self.record()
    def pad(self):return self.robot.pad_pose()[0]
    def cmd(self,target,grip,max_step):
        delta=np.asarray(target)-self.pad()
        delta*=min(1.0,max_step/max(np.linalg.norm(delta),1e-12))
        current=self.env.sim.data.site_xmat[self.env.robots[0].eef_site_id].reshape(3,3)
        omega=Rotation.from_matrix(self.orientation @ current.T).as_rotvec()
        return np.r_[np.clip(delta/.05,-1,1),np.clip(omega/.5,-.5,.5),grip]
    def go(self,xy,height,grip,limit=.024,tol=.0025,budget=120):
        target=np.r_[xy,self.z+height]
        for i in range(budget):
            if i>=2 and np.linalg.norm(self.pad()-target)<tol:return
            self.step(self.cmd(target,grip,limit))
        raise Unreached("waypoint timeout "+self.phase+" "+str(np.round(self.pad()-target,4)))
    def hold(self,xy,height,grip,n):
        for i in range(n):self.step(self.cmd(np.r_[xy,self.z+height],grip,.010))
    def point(self):
        cal=camera_calibration(self.env);write(self.f/"calibration.json",cal)
        if self.pilot:
            return self.rows[-1]["positions"][0,:2].copy()
        dst=self.f/"point_incoming";dst.mkdir(exist_ok=True)
        value=obtain(self.obs,self.p,self.e["family"],dst)
        pos=pixel_at_top(value,cal,.040,ApproachConfig());self.points["incoming"]=dict(pixel=value,world=pos.tolist(),frame=len(self.a))
        return pos[:2]
    def overview(self,stage):
        # Causal registered overview before the arm descends at the corresponding root.
        d=self.f/stage;d.mkdir(exist_ok=True)
        np.savez_compressed(d/"overview.npz",**self.history[-1],frame=len(self.a))
    def root(self,stage,ref):
        g=self.f/stage;g.mkdir(exist_ok=True)
        now=measure(self.rows[-1],self.e,ref,stage)
        if self.mon.accumulator.ever_fallen[1:3].any() or now["instant"]:
            raise Unreached("root already terminal or a protected neighbor fell: "+stage)
        frame=len(self.a);prompt=OPEN if stage=="open" else CLOSE
        np.savez_compressed(g/"observation.npz",**{k:np.stack([self.history[0][k],self.history[-1][k]]) for k in self.history[0]},
            history_frames=[frame-5,frame])
        self.roots[stage]=dict(frame=frame,t_s=frame/20,reference_axial_m=ref.tolist(),initial=now,prompt=prompt,
            ever_fallen=self.mon.accumulator.ever_fallen[:3].tolist())
    def label(self,stage,ref):
        fallen=self.mon.accumulator.ever_fallen[1:3]
        now=measure(self.rows[-1],self.e,ref,stage)
        ok=qualified(self.rows,self.e,ref,stage,fallen)
        self.checks[stage]=dict(qualified=ok,frame=len(self.a),geometry=now)
        if not ok:raise Unreached("unqualified "+stage+" endpoint")
    def execute(self):
        for _ in range(12):self.step(SETTLE_ACTION)
        pick=self.point();center=self.center;axis=self.axis
        ref=axial(self.rows[-1],self.e)
        self.slide(-1,ref,"open")
        self.go(center+np.array([-.105,-.075]),.138,-1)
        self.overview("open")
        self.slide(1,ref,"open")
        self.hold(self.pad()[:2],.09,-1,8)
        self.label("open",ref)
        self.phase="pick_incoming"
        self.go(pick,.098,-1);self.go(pick,.021,-1,limit=.012)
        self.hold(pick,.021,1,12)
        self.go(pick,.106,1,limit=.012)
        self.phase="transport_insert"
        self.go(center,.106,1);self.go(center,.021,1,limit=.010)
        self.hold(center,.021,-1,8);self.go(center,.099,-1,limit=.014)
        self.hold(center,.099,-1,22)
        ph=self.mon.summary()
        self.checks["insertion"]=dict(frame=len(self.a),placed_stable=ph["placed_stable"],chain=ph["pickup_chain"],success=ph["success"],events=ph["first_event_seconds"])
        if not ph["success"]:raise Unreached("stable physical insertion not reached")
        ref=axial(self.rows[-1],self.e)
        self.slide(-1,ref,"close")
        self.go(center+np.array([-.105,-.075]),.138,-1)
        self.overview("close")
        self.slide(1,ref,"close")
        self.phase="settle_closed_row"
        self.hold(self.pad()[:2],.09,-1,23)
        self.label("close",ref)
    def slide(self,sign,ref,stage):
        i=1 if sign==-1 else 2
        xy=self.rows[-1]["positions"][i,:2].copy()
        self.phase=f"{stage}_approach_{sign}"
        self.go(xy,.090,-1);self.go(xy,.018,-1,limit=.012)
        self.hold(xy,.018,1,9)
        if sign==1:self.root(stage,ref)
        self.phase=f"{stage}_slide_{sign}"
        stop=self.center+sign*self.axis*(.054 if stage=="open" else .035)
        self.go(stop,.018,1,limit=.006,tol=.002)
        self.hold(stop,.018,1,3);self.hold(stop,.018,-1,7)
        self.go(stop,.090,-1,limit=.020)
    def finish(self,reason):
        self.movie.close()
        trace={key:np.stack([r[key] for r in self.rows]) for key in ("t","positions","quaternions","footprint","tilt_deg","robot_contact","side_support","base_on_table")}
        np.savez_compressed(self.f/"source.npz",actions=self.a,phases=self.phases,states=self.states,**trace)
        write(self.f/"source.json",dict(family=self.e["family"],seed=self.e["seed"],split=self.e.get("split","pilot"),steps=len(self.a),roots=self.roots,
                checks=self.checks,terminal=self.phase,reason=reason,points=self.points,final_native=self.mon.summary()))
        self.env.close();print(self.e["family"],self.roots.keys(),self.checks,reason,flush=True)
def run(p,e,pilot=False):
    if (p/"families"/e["family"]/"source.json").exists():return
    obj=Source(p,e,pilot);reason=None
    try:obj.execute()
    except (Unreached,PointUnavailable) as exc:reason=str(exc)
    except Exception as exc:
        reason="technical failure: "+repr(exc)
        raise
    finally:obj.finish(reason)
if __name__=="__main__":
    if sys.argv[1]=="pilot":
        p=Path.home()/"mahjong-runs/row-e-dev";e=layout(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]));run(p,e,True)
    else:
        e=next(r for r in json.loads((P/"protocol.json").read_text())["families"] if r["family"]==sys.argv[1]);run(P,e)
