"""Common evaluator for actual organized-v1 physical states, including both terminal criteria."""
import numpy as np
from outcomes import conditions, geometry, new_state, return_ok

class Endpoints:
    def __init__(self,env,mon,spec,order):
        self.base = new_state(env,mon,spec)
        self.mon = mon
        self.order = order
        self.violated = np.zeros((5+int(self.base['box']),5),bool)
        self.background_start = mon.accumulator.records[-1].get('background_xy')
        self.background_bad = False
        self.acquired = False
        self.incoming_side_since = None
        self.first = {}
        self.tails = [0,0]
        self.final = {}
        self.pad_ids = [min(side) for side in mon.pad_ids]

    def update(self,env,start,frame,phase):
        acc=self.mon.accumulator
        records=acc.records[start:]
        if not records:
            raise RuntimeError('Missing physics samples')
        for r in records:
            if self.acquired and r['side_support'][0]:
                if self.incoming_side_since is None:
                    self.incoming_side_since = r['t']
                if r['t']-self.incoming_side_since >= self.mon.spec.criteria['side_support_duration_s']-1e-10:
                    self.violated[0,0] = True
            else:
                self.incoming_side_since = None
            if self.background_start is not None:
                drift=np.linalg.norm(r['background_xy']-self.background_start,axis=1)
                self.background_bad |= bool(np.any(drift>.012) or np.any(r['background_up']<np.cos(np.deg2rad(30))))
            active,event=conditions(r,self.base,phase,self.acquired,None,self.order['box_permission'])
            self.violated |= active & event
        self.violated[1:5,0] |= acc.ever_fallen[1:5]
        s=self.mon.summary()
        self.acquired |= bool(s['pickup_chain'] and s['placed_stable'])
        g=geometry(records[-1],self.base)
        pads=env.sim.data.geom_xpos[self.pad_ids]
        clear=bool(pads.mean(0)[2]>=self.base['table']+.105 and np.linalg.norm(pads[0]-pads[1])>=.045
                   and not records[-1]['robot_contact'][:5].any())
        returned=not self.base['box'] or bool(return_ok(records[-1]['aisle_box_xyz'],self.base['origin_box'])
                                              and not records[-1]['aisle_box_contact'][0])
        safe=not self.violated.any() and not self.background_bad
        core=bool(clear and self.acquired and g['seated'] and returned and safe)
        for j,flag in enumerate((core,core and g['closed'])):
            self.tails[j]=self.tails[j]+1 if flag else 0
        for key,flag in [('grasped',s['grasped']),('lifted',s['lifted']),('transported',s['transported']),
                         ('inserted_stable',self.acquired),('core_ever',self.tails[0]>=20),
                         ('tidy_ever',self.tails[1]>=20)]:
            if flag:self.first.setdefault(key,frame)
        self.final=dict(seated=g['seated'],tidy=g['closed'],clear=clear,returned=returned,
                        gap_ready=g['open'],grasped=s['grasped'],lifted=s['lifted'],transported=s['transported'],
                        released=s['released'],stable_insertion_ever=self.acquired,protected_intact=safe,
                        protected_fallen=list(s['protected_fallen']),incoming_ever_fallen=s['incoming_fallen'],
                        background_violation=self.background_bad,violation_by_predicate=self.violated.tolist(),
                        step_success=bool(self.tails[0]>=20 and s['placed_stable']),
                        pad_height_above_table_mm=1000*(pads.mean(0)[2]-self.base['table']),
                        pad_separation_mm=1000*np.linalg.norm(pads[0]-pads[1]),
                        native_stable_at_end=bool(s['placed_stable']),
                        adjacent_m=g['adjacent'],core_tail_steps=self.tails[0],tidy_tail_steps=self.tails[1])

    def result(self):
        core,tidy=(bool(n>=20 and self.final.get('native_stable_at_end')) for n in self.tails)
        required=self.order['end_condition']=='tidy_withdraw'
        p=self.mon.summary()
        return dict(core=core,tidy=tidy,as_instructed=tidy if required else core,
                    tidy_required=required,events=self.first,final=self.final,
                    violation=bool(self.violated.any() or self.background_bad or
                          (self.order['box_permission']=='return' and not self.final.get('returned',False))),
                    background_violation=self.background_bad,
                    predicate_violation=self.violated.tolist(),fallen_neighbors=p['protected_fallen'],
                    incoming_ever_fallen=p['incoming_fallen'])
