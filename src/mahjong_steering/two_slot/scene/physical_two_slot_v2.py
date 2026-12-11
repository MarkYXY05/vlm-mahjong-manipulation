"""Two-slot adaptation of the archived native monitor; all four neighbors protected.

Side-support geometry is adapted from the earlier verified scene.support. A fall
is sustained distal-side support by the table or another tile, never tilt alone.
Gripper-only contact is excluded. All measured arrays precede their labels.
"""
import copy
from itertools import product
import math

import numpy as np


def contact_support(positions, rotations, contacts, geom_to_tile, table_geoms, height):
    side=np.zeros(len(positions),bool); base=np.zeros(len(positions),bool)
    for ga,gb,point,normal in contacts:
        for a,b in ((ga,gb),(gb,ga)):
            if a not in geom_to_tile or (b not in table_geoms and b not in geom_to_tile): continue
            i=geom_to_tile[a]; rot=rotations[i]
            if rot[2,2]>.985:
                if b in table_geoms: base[i]=True
                continue
            rel=np.asarray(point)-positions[i]; local=rot.T@rel
            if b in table_geoms and local[2]<-.40*height and abs(normal[2])>.7: base[i]=True
            if local[2]>.22*height and rel[2]<.001 and abs(normal[2])>.22: side[i]=True
    return side,base


class EventAccumulator:
    def __init__(self,spec):
        self.spec=spec; self.records=[]; self.events={}; self.start=None
        self.side_start=np.full(len(spec.object_names),np.nan)
        self.ever_fallen=np.zeros(len(spec.object_names),bool)
        self.grasp_start=None; self.initial_positions=None

    def snapshot(self):
        return copy.deepcopy({k:v for k,v in self.__dict__.items() if k!='spec'})

    def restore(self,state):
        for key,value in copy.deepcopy(state).items():
            if key not in self.__dict__ or key=='spec': raise ValueError('Invalid monitor snapshot field')
            setattr(self,key,value)

    def _event(self,key,t):
        if key not in self.events: self.events[key]=float(t-self.start)

    def add(self,record):
        r=copy.deepcopy(record); t=float(r['t'])
        if self.records and t==self.records[-1]['t']: return
        if self.records and t<self.records[-1]['t']: raise ValueError('Time moved backwards: restore/reset monitor too')
        if self.start is None:
            self.start=t; self.initial_positions=r['positions'].copy()
        self.records.append(r)
        for i,name in enumerate(self.spec.object_names):
            if r['side_support'][i]:
                if np.isnan(self.side_start[i]): self.side_start[i]=t
                if t-self.side_start[i]>=self.spec.criteria['side_support_duration_s']-1e-10:
                    self.ever_fallen[i]=True; self._event('fall:'+name,t)
            else: self.side_start[i]=np.nan
        incoming=self.spec.object_names.index('incoming')
        if np.all(r['pad_contacts'][incoming]):
            if self.grasp_start is None: self.grasp_start=t
            if t-self.grasp_start>=self.spec.criteria['grasp_duration_s']-1e-10: self._event('grasped',t)
        else: self.grasp_start=None
        if 'grasped' in self.events:
            if not r['base_on_table'][incoming] and r['bottom_z'][incoming]-r.get('table_z',.90)>=self.spec.criteria['lift_clearance_m']:
                if np.all(r['pad_contacts'][incoming]): self._event('lifted',t)
            if 'lifted' in self.events and np.linalg.norm(r['positions'][incoming,:2]-self.initial_positions[incoming,:2])>=self.spec.criteria['transport_distance_m']:
                if np.all(r['pad_contacts'][incoming]): self._event('transported',t)
            if r['action'][6]<0 and not r['robot_contact'][incoming]: self._event('released',t)
        if self._selected(r): self._event('selected',t)

    def _selected(self,r):
        i=self.spec.object_names.index('incoming'); xy=r['footprint'][i]
        # Fixed registered slot footprint. Current neighbors additionally must not
        # overlap the incoming planar footprint in the gap task.
        centered=np.all(np.abs(xy-np.asarray(self.spec.target_xy))<=np.asarray(self.spec.criteria['target_half_size_xy_m'])+1e-9)
        if not centered: return False
        if self.spec.protected_names:
            slot=self.spec.slots[self.spec.chosen_slot]; row=np.asarray(slot['row_axis_xy'])
            points=xy@row
            left=r['footprint'][self.spec.object_names.index(slot['neighbors'][0])]@row
            right=r['footprint'][self.spec.object_names.index(slot['neighbors'][1])]@row
            return bool(points.min()>=left.max()-.0005 and points.max()<=right.min()+.0005)
        return True

    def summary(self):
        names=self.spec.object_names; protected=[n for n in self.spec.protected_names if self.ever_fallen[names.index(n)]]
        result=dict(selected=False,grasped='grasped' in self.events,lifted='lifted' in self.events,
                    transported='transported' in self.events,released='released' in self.events,
                    placed_stable=False,stable_insert=False,protected_fallen=protected,
                    incoming_fallen=bool(self.ever_fallen[names.index('incoming')]),pickup_chain=False,success=False,
                    first_event_seconds=dict(self.events),first_failure_stage=None,
                    simulation_seconds=0.,per_tile={},geometry={},chosen_slot=self.spec.chosen_slot,
                    object_names=list(names),active_mask=list(self.spec.active_mask),
                    protected_fallen_by_object={n:bool(self.ever_fallen[names.index(n)]) for n in self.spec.protected_names})
        if not self.records: return result
        last=self.records[-1]; t=last['t']; i=names.index('incoming')
        result['selected']=self._selected(last); result['simulation_seconds']=float(t-self.start)
        result['per_tile']={name:dict(base_on_table=bool(last['base_on_table'][j]),side_support=bool(last['side_support'][j]),
                                    ever_fallen=bool(self.ever_fallen[j]),tilt_deg=float(last['tilt_deg'][j])) for j,name in enumerate(names)}
        result['geometry']=copy.deepcopy(last.get('geometry',{}))
        # Include the sample immediately preceding the window boundary so missing
        # data can never silently shorten a 1-second stability requirement.
        window=self.spec.criteria['stable_window_s']; tail=[]
        for r in reversed(self.records):
            tail.append(r)
            if t-r['t']>=window-1e-9: break
        tail=tail[::-1]
        duration=tail[-1]['t']-tail[0]['t']
        if duration>=window-1e-9 and result['released']:
            xyz=np.stack([r['positions'][i] for r in tail]); q=np.stack([r['quaternions'][i] for r in tail])
            dots=np.abs(q@q[0]); angles=np.degrees(2*np.arccos(np.clip(dots,-1,1)))
            gap=np.diff([r['t'] for r in tail])
            supported=all(r['base_on_table'][i] and not r['side_support'][i] and not r['robot_contact'][i] and self._selected(r) for r in tail)
            result['placed_stable']=bool(supported and gap.max(initial=0)<=.051 and
                    np.linalg.norm(np.ptp(xyz,axis=0))<=self.spec.criteria['stable_position_extent_m'] and
                    angles.max()<=self.spec.criteria['stable_rotation_from_start_deg'])
        result['stable_insert']=bool(result['placed_stable'] and self.spec.protected_names)
        result['pickup_chain']=bool(all(result[k] for k in ('grasped','lifted','transported','released')))
        # User-confirmed before any formal custom trial: the incoming tile may
        # recover from a fall. Protected-neighbor falls remain latched violations.
        result['success']=bool(result['placed_stable'] and result['pickup_chain'] and not protected)
        if result['placed_stable']: self._event('placed_stable',t)
        if result['success']: self._event('success',t)
        result['first_event_seconds']=dict(self.events)
        if not result['success']:
            if protected: result['first_failure_stage']='protected_tile_fall'
            elif result['incoming_fallen'] and last['side_support'][i]: result['first_failure_stage']='incoming_tile_fall'
            else:
                result['first_failure_stage']=next((name for name in ('grasped','lifted','transported','released','selected','placed_stable') if not result[name]),None)
        return result


class PhysicalEventMonitor:
    """500Hz substep archive and event state. No simulator state or action writes."""
    def __init__(self,env,spec):
        import mujoco
        self.env=env; self.spec=spec; self.action=np.zeros(7); self.action[-1]=-1.
        self.accumulator=EventAccumulator(spec); self._original_step=None
        raw=env.env; m=env.sim.model
        # Isolated derived-state computation: never forward/update the live data
        # merely to observe it. This preserves native returned images and exact
        # numerical integration while resolving mj_step's one-substep pose lag.
        self.audit_data=mujoco.MjData(m._model)
        self.audit_state=np.empty(mujoco.mj_stateSize(m._model,mujoco.mjtState.mjSTATE_INTEGRATION))
        self.bodies=[m.body_name2id(raw.objects_dict[n].root_body) for n in spec.object_names]
        self.geom_to_tile={m.geom_name2id(g):i for i,n in enumerate(spec.object_names) for g in raw.objects_dict[n].contact_geoms}
        self.table_geoms={i for i in range(m.ngeom) if 'table_collision' in (m.geom_id2name(i) or '')}
        if not self.table_geoms: raise ValueError('Native table collision geometry not found')
        self.robot_geoms={i for i in range(m.ngeom) if (m.geom_id2name(i) or '').startswith(('robot0_','gripper0_'))}
        self.hand_geoms={i for i in self.robot_geoms if (m.geom_id2name(i) or '').startswith('gripper0_')}
        self.background_bodies = [m.body_name2id(raw.objects_dict[n].root_body) for n in spec.layout.get('background_tiles', {})]
        obstacle = raw.objects_dict.get('aisle_box')
        self.obstacle_geoms = {m.geom_name2id(g) for g in obstacle.contact_geoms} if obstacle else set()
        self.obstacle_body = m.body_name2id(obstacle.root_body) if obstacle else None
        gripper=raw.robots[0].gripper
        self.pad_ids=[{m.geom_name2id(g) for g in gripper.important_geoms[k]} for k in ('left_fingerpad','right_fingerpad')]
        self.local_vertices=np.array(list(product(*[[-h,h] for h in spec.criteria['tile_half_size_xyz_m']])))
        self.table_z=float(raw.table_offset[2])
        self.reset(env)

    def reset(self,env=None):
        if env is not None: self.env=env
        self.accumulator=EventAccumulator(self.spec)
        self.update()

    def attach(self):
        """Wrap the native integrator once; the physics step itself is unchanged."""
        sim=self.env.sim
        old=getattr(sim,'_mahjong_original_step',None)
        self._original_step=sim.step if old is None else old
        sim._mahjong_original_step=self._original_step
        def step():
            self._original_step()
            self.update()
        sim.step=step

    def sample(self):
        import mujoco
        sim=self.env.sim; m=sim.model; d=self.audit_data
        state_type=mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_getState(m._model,sim.data._data,self.audit_state,state_type)
        mujoco.mj_setState(m._model,d,self.audit_state,state_type)
        mujoco.mj_forward(m._model,d)
        positions=d.xpos[self.bodies].copy(); rotations=d.xmat[self.bodies].reshape(-1,3,3).copy()
        q=d.xquat[self.bodies].copy(); vertices=self.local_vertices[None]@rotations.transpose(0,2,1)+positions[:,None,:]
        contacts=[]; robot=np.zeros(len(self.bodies),bool); pads=np.zeros((len(self.bodies),2),bool)
        neighbor=np.zeros((len(self.bodies),len(self.bodies)),bool)
        hand_tile=np.zeros(len(self.bodies),bool)
        box_contact=np.zeros(2,bool)  # gripper, incoming
        for c in d.contact[:d.ncon]:
            if c.dist>0: continue
            contacts.append((int(c.geom1),int(c.geom2),c.pos.copy(),c.frame[:3].copy()))
            for a,b in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if a in self.obstacle_geoms:
                    box_contact[0] |= b in self.hand_geoms
                    box_contact[1] |= self.geom_to_tile.get(b) == 0
                if a not in self.geom_to_tile: continue
                j=self.geom_to_tile[a]; robot[j]|=b in self.robot_geoms
                hand_tile[j] |= b in self.hand_geoms
                for k,ids in enumerate(self.pad_ids): pads[j,k]|=b in ids
                if b in self.geom_to_tile: neighbor[j,self.geom_to_tile[b]]=True
        side,base=contact_support(positions,rotations,contacts,self.geom_to_tile,self.table_geoms,self.spec.criteria['tile_height_m'])
        geometry={}
        slots={}
        for key,slot in self.spec.slots.items():
            projected=vertices[:,:,:2]@np.asarray(slot['row_axis_xy'])
            left=projected[self.spec.object_names.index(slot['neighbors'][0])]
            right=projected[self.spec.object_names.index(slot['neighbors'][1])]
            inc=projected[0]
            slots[key]=dict(clear_gap_m=float(right.min()-left.max()),incoming_row_extent_m=float(np.ptp(inc)),
                            incoming_clearances_m=[float(inc.min()-left.max()),float(right.min()-inc.max())])
        geometry=dict(selected_slot=self.spec.chosen_slot,slots=slots,**slots[self.spec.chosen_slot])
        site=self.env.robots[0].eef_site_id
        r=dict(t=float(d.time),positions=positions,quaternions=q,side_support=side,base_on_table=base,
               robot_contact=robot,pad_contacts=pads,tile_contact=neighbor,bottom_z=vertices[:,:,2].min(axis=1),
               footprint=vertices[:,:,:2],action=self.action.copy(),table_z=self.table_z,
               tilt_deg=np.degrees(np.arccos(np.clip(rotations[:,2,2],-1,1))),geometry=geometry,
               eef_xyz=d.site_xpos[site].copy(),eef_rotmat=d.site_xmat[site].reshape(3,3).copy(),
               physics=sim.get_state().flatten().copy(),
               slot_centers_xy=np.asarray([self.spec.slots[k]['center_xy'] for k in ('a','b')]),
               slot_neighbor_indices=np.asarray([[self.spec.object_names.index(n) for n in self.spec.slots[k]['neighbors']] for k in ('a','b')],dtype=np.int64),
               chosen_slot_index=np.int64(0 if self.spec.chosen_slot=='a' else 1),
               active_mask=np.asarray(self.spec.active_mask,dtype=bool))
        if 'scene_profile' in self.spec.layout:
            r.update(hand_tile_contact=hand_tile, aisle_box_contact=box_contact)
            if self.obstacle_body is not None:
                r.update(aisle_box_xyz=d.xpos[self.obstacle_body].copy(),
                         aisle_box_up_z=np.float64(d.xmat[self.obstacle_body,8]))
        if self.background_bodies:
            r['background_xy'] = d.xpos[self.background_bodies, :2].copy()
            r['background_up'] = d.xmat[self.background_bodies, 8].copy()
        return r

    def update(self,env=None,action=None,sim_time=None):
        if env is not None and env is not self.env: raise ValueError('Monitor is bound to another environment')
        if action is not None:
            a=np.asarray(action,float)
            if a.shape!=(7,) or not np.isfinite(a).all(): raise ValueError('Expected finite native action[7]')
            self.action=a.copy()
        actual=float(self.env.sim.data.time)
        if sim_time is not None and abs(float(sim_time)-actual)>1e-8: raise ValueError('Wrong simulation time')
        if self.accumulator.records and actual==self.accumulator.records[-1]['t']: return None
        self.accumulator.add(self.sample())
        return None

    def summary(self): return self.accumulator.summary()
    def snapshot(self): return dict(accumulator=self.accumulator.snapshot(),action=self.action.copy())
    def restore(self,state):
        self.accumulator.restore(state['accumulator']); self.action=np.asarray(state['action']).copy()

    def arrays(self):
        rows=self.accumulator.records
        return {k:np.stack([r[k] for r in rows]) for k in rows[0] if k!='geometry'}
