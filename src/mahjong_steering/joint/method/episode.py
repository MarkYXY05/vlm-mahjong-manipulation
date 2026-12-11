"""Reset-to-terminal closed loop. Simulation truth is confined to logging, labels and terminal events."""
from collections import deque
import copy,csv,hashlib,json,os,shutil,sys,time
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image
from scenes_f import DATA,IDS,F,read,write,setup
from visual import PUBLIC,packet_id,packet,archive,image_at
from live_input import build,estimated,world
from outcomes import new_state,geometry,conditions,error,return_ok
from motor import Client
from working_pad import PushApproach,visual_direction
from policy_io import prepare_observation,sample_seed,SETTLE_ACTION
from shared_pick import RobotApproach,ApproachConfig,camera_calibration,PointUnavailable
from grasp_xy import GraspCorridor
from insertion_xy import InsertionGuide
from gap_overhead import held_hover
from markerless_crops import capture_wrist_rig
from withdrawal_roots import CAMERA_STATE

PC=read(F/"handoff_inputs/overhead_protocol.json");IC=read(F/"handoff_inputs/aperture_protocol.json")
CFG=ApproachConfig(**PC['approach'])
def movie(obs):return np.concatenate([obs[k][::-1,::-1] for k in ('agentview_image','robot0_eye_in_hand_image')],axis=1)
def brief(obs):return {k:obs[k].copy() for k in CAMERA_STATE}
def tojson(x):
    if isinstance(x,(list,tuple)):return [tojson(v) for v in x]
    if isinstance(x,dict):return {k:tojson(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x
class Handoff(Exception):pass
def notify_release(_):raise Handoff()
class Guide:
    def __init__(self,env,choice,loc,cal):
        self.choice=choice;self.stage=choice['stage'];self.cal=cal;self.loc=loc
        target=choice.get('target')
        h=.084 if target=='box' else (.020 if choice.get('method')=='push' else .040)
        self.contact=world(choice.get('contact'),cal,h);self.stop=world(choice.get('stop'),cal,.040 if self.stage in ('open','close') else 0.)
        self.gap=loc.get('goal_world_estimate');self.corr=None;self.insert=None
        if self.stage=='pick' and self.contact is None:self.contact=loc.get('incoming_top_world_estimate')
        target_xyz=self.contact if self.contact is not None else self.gap
        if target_xyz is None:target_xyz=env.robots[0].sim.data.site_xpos[env.robots[0].eef_site_id]
        axis=visual_direction(choice,cal) if self.stage in ('open','close') and choice.get('method')=='push' else None
        self.robot=(RobotApproach(env.robots[0],env.sim,target_xyz,CFG) if axis is None
                    else PushApproach(env.robots[0],env.sim,target_xyz,CFG,axis))
        if self.stage=='pick':
            if self.contact is None:raise PointUnavailable('missing_pick_reference')
            self.corr=GraspCorridor(self.robot,np.array(self.contact),PC['grasp_corridor'])
        if self.stage=='insert':
            if self.gap is None:raise PointUnavailable('missing_visual_gap')
            self.insert=InsertionGuide(self.robot,np.array(self.gap),IC)
    def snapshot(self):
        return dict(corr=None if self.corr is None else {k:getattr(self.corr,k) for k in ('steps','reached_low','closed','active','changed')},
            insert=None if self.insert is None else dict(phase=self.insert.phase,opening=self.insert.opening.snapshot()))
    def restore(self,s):
        if s['corr']:
            for k,v in s['corr'].items():setattr(self.corr,k,v)
        if s['insert']:
            self.insert.phase=s['insert']['phase'];self.insert.opening.restore(s['insert']['opening'])
    def action(self,a,branch=False):
        if self.corr is not None:return self.corr.action(a)[0]
        if self.insert is not None:
            try:return self.insert.action(a,notify_release)[0]
            except Handoff:
                if not branch:raise
                # A fixed-spec branch releases horizontal guidance on the semantic transition.
                self.insert.phase='branch_free';return a
        return a
def await_observer(env,obs,e,choice,history,previous,dest):
    fixed=image_at(env,'agentview');wrist=image_at(env,'robot0_eye_in_hand')
    language=e['language'];info=dict(last_plan=choice,observed_history=history)
    h=hashlib.blake2b(digest_size=12)
    for content in (fixed,wrist,previous):h.update(np.ascontiguousarray(content).tobytes())
    h.update(json.dumps([language,info],sort_keys=True).encode());key=h.hexdigest()
    p=packet(key,env,obs,[language],info,kind='live',previous=previous)
    while not (p/'response.json').is_file():time.sleep(.7)
    return archive(p,dest)
def markerless_seal(env,p):
    for view,camera in [('fixed','agentview'),('wrist','robot0_eye_in_hand')]:
        with Image.open(p/(view+'.png')) as im:np.testing.assert_array_equal(np.array(im),image_at(env,camera))
def choose_root(snaps,e):
    # Enroll stages by a predeclared priority, actual source visits only. Never consult branch outcomes.
    roots=[]
    stage_order=(['return','close','open','park','bypass','withdraw','insert','pick','transport'] if e['seed']%2
        else ['open','close','park','bypass','return','pick','withdraw','insert','transport'])
    for st in stage_order:
        cand=[v for v in snaps if v['stage']==st]
        if cand:
            definite=[v for v in cand if v['at_contact']]
            roots.append((definite or cand)[0])
        if len(roots)==2:break
    return roots

def run(e,arm,dest):
    folder=dest/e['case_id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').is_file():return
    env,obs,mon,spec=setup(e);motor=Client();scorer=None
    if arm!='first' and arm!='source':
        from rank_rpc import RankClient
        scorer=RankClient()
    instruction=e['language'].lower()
    seen_box='amber' in instruction
    language_permission=('return' if 'return it' in instruction else 'fixed') if seen_box else 'none'
    assert language_permission==e['box_permission']
    cal=camera_calibration(env);rig=capture_wrist_rig(env,obs);hist=deque([brief(obs)],maxlen=6)
    actions=[];phases=[];states=[env.get_sim_state().copy()];events=[];snapshots=[];decisions=[];calls=[]
    case=e['case_id'];scratch=Path(os.environ['R'])/'source_scratch'/case
    if arm=='source':scratch.mkdir(exist_ok=True,parents=True)
    b=new_state(env,mon,spec);num=5+int(b['box'])
    violated=np.zeros((num,5),bool);acquired=False;ever_lost=False;first_reach={};lastphys={};stable_tail=0
    video=imageio.get_writer(str(folder/'dual.mp4'),fps=20,codec='libx264',macro_block_size=1);video.append_data(movie(obs))
    current=None;previous=None;pixels=None;vis_seated=False;reason=None;success=False;used=0;rounds=0;query=0
    background_start = mon.accumulator.records[-1].get('background_xy')
    background_violation = False
    close_required = e.get('end_condition', 'tidy_withdraw') == 'tidy_withdraw'
    def advance(a,phase):
        nonlocal obs,acquired,ever_lost,stable_tail,success,lastphys,background_violation
        offset=len(mon.accumulator.records);obs,*_=env.step(np.asarray(a).tolist());hist.append(brief(obs));actions.append(np.array(a));phases.append(phase)
        states.append(env.get_sim_state().copy());video.append_data(movie(obs))
        s=mon.summary();r=mon.accumulator.records[-1];g=geometry(r,b)
        for rec in mon.accumulator.records[offset:]:
            if background_start is not None:
                drift = np.linalg.norm(rec['background_xy'] - background_start, axis=1)
                background_violation |= bool((drift > .012).any() or (rec['background_up'] < np.cos(np.deg2rad(30))).any())
            mask,status=conditions(rec,b,phase,acquired,None,e['box_permission']);violated[:]|=mask&status
        violated[1:5,0]|=mon.accumulator.ever_fallen[1:5]
        if acquired and mon.accumulator.ever_fallen[0]:violated[0,0]=True
        ever_lost|=bool(acquired and not g['seated']);acquired|=bool(s['pickup_chain'] and s['placed_stable'])
        for key,flag in [('grasped',s['grasped']),('lifted',s['lifted']),('transported',s['transported']),('inserted',acquired),('closed',g['closed'] and acquired)]:
            if flag and key not in first_reach:first_reach[key]=len(actions)
        ids=[next(iter(v)) for v in mon.pad_ids];p=env.sim.data.geom_xpos[ids];pad=p.mean(0)
        clear=bool(pad[2]>=b['table']+.105 and np.linalg.norm(p[0]-p[1])>=.045 and not r['robot_contact'][:5].any())
        returned=not b['box'] or bool(return_ok(r['aisle_box_xyz'],b['origin_box']) and not r['aisle_box_contact'][0])
        stable_tail=stable_tail+1 if clear and acquired and (g['closed'] if close_required else g['seated']) and returned and not violated.any() and not background_violation else 0
        success=bool(stable_tail>=20 and s['placed_stable'])
        lastphys=dict(geometry=g,clear=clear,returned=returned,stable_tail=stable_tail)
    try:
        for _ in range(10):advance(SETTLE_ACTION,'reset')
        entry=read(DATA/'families'/e.get('view_id',e['family_id'])/'reset.json')
        public=PUBLIC/'reset'/entry['packet'];markerless_seal(env,public);raw=archive(public,folder/'vlm/reset')
        choice=raw['orders'][entry['cases'].index(case)];calls.append(dict(id=entry['packet'],phase='reset',answer=choice,frame=len(actions)))
        loc,pixels=estimated(raw,choice,cal);previous=movie(obs).copy()
        while used<240 and rounds<9:
            stage=choice['stage'];first_reach.setdefault('VLM_'+stage,len(actions))
            if stage in ('done','inspect') or choice.get('pair') not in ('a','b'):
                reason='observer_abstention' if stage!='done' else 'observer_declared_done'
                if stage=='done':
                    for _ in range(20):advance(np.r_[np.zeros(6),actions[-1][6]],'settle')
                break
            if loc.get('goal_world_estimate') is None:raise PointUnavailable('unresolved_visual_pair')
            guide=Guide(env,choice,loc,cal);ready=True
            if stage=='insert' and current!='insert' and choice.get('held',False):
                for cmd,ph in held_hover(guide.robot,np.array(guide.gap),PC['held_hover']):advance(cmd,ph)
                guide=Guide(env,choice,loc,cal)
            elif stage in ('open','pick','park','return','close') and (current!=stage or choice.get('target')!=calls[-2]['answer'].get('target') if len(calls)>1 else True) and not choice.get('held',False):
                if guide.contact is None:raise PointUnavailable('contact_abstention')
                for _ in range(CFG.max_steps if stage=="pick" else 220):
                    cmd=guide.robot.command()
                    if cmd is None:break
                    advance(cmd,'visual_preposition')
                ready=guide.robot.ready
            if not ready:reason='preposition_timeout';break
            obs=env.env._get_observations(force_update=True);hist[-1]=brief(obs)
            current=stage;local=0;trigger='stage_observation_budget'
            limit=60 if stage=='pick' else 30
            while local<limit and used<240 and not success:
                query+=1;seeds=[sample_seed(e['seed'],query,i) for i in range(1,5)]
                proposals,noise=motor.query(prepare_observation(obs,choice['prompt']),seeds)
                idx=0;scores=None;frame=len(actions)
                inp=build([hist[0],hist[-1]],loc,cal,rig,choice,seen_box,language_permission,vis_seated,proposals[:,:5])
                if scorer is not None:idx,scores=scorer.choose(arm,stage,inp)
                position,ap=guide.robot.pad_pose();target=choice.get('target');row=mon.accumulator.records[-1]
                contact=bool(row['robot_contact'][IDS.index(target)]) if target in IDS else bool(row.get('aisle_box_contact',[0])[0])
                meta=dict(stage=stage,choice=choice,frame=frame,query=query,loc=loc,pixels=pixels,guide=guide.snapshot(),at_contact=contact,visual_seated=vis_seated,physical_seated=acquired,
                    pad=position.tolist(),aperture=ap,stage_point=None if guide.stop is None else guide.stop.tolist(),seeds=seeds)
                if arm=='source':
                    # Cache the earliest general and earliest actual-contact frame per stage only.
                    if not any(z['stage']==stage and z['at_contact']==contact for z in snapshots):
                        snapshots.append(meta);d=scratch/str(frame);d.mkdir(exist_ok=True)
                        np.savez_compressed(d/'observation.npz',**inp);np.savez_compressed(d/'proposals.npz',actions=proposals,noise=noise,seeds=seeds)
                        np.savez_compressed(d/'history.npz',**{k:np.stack([hist[0][k],hist[-1][k]]) for k in CAMERA_STATE})
                actual=0
                for native in proposals[idx,:min(5,240-used,limit-local)]:
                    try:cmd=guide.action(native)
                    except Handoff:trigger='measured_opening';break
                    advance(cmd,stage);local+=1;used+=1;actual+=1
                decisions.append(dict(frame=frame,stage=stage,query=query,chosen=idx,seeds=seeds,scores=scores,first_steps=actual,proposals=proposals[:,:5].tolist()))
                if trigger=='measured_opening' or success:break
                if mon.accumulator.ever_fallen[1:5].any():reason='protected_tile_fell';break
                if stage=='pick' and guide.corr.closed and guide.corr.reached_low and position[2]>guide.contact[2]+.035:
                    trigger='gripper_lifted_after_close';break
            if reason or success or used>=240:break
            rounds+=1
            if rounds>=9:break
            msg=[dict(phase=c['answer']['stage'],decision=c['answer'].get('reason','')) for c in calls]+[dict(phase=stage,prompt=choice['prompt'],trigger=trigger,motor_steps=local)]
            raw=await_observer(env,obs,e,choice,msg,previous,folder/'vlm'/f'{rounds:02d}')
            previous=movie(obs).copy();choice=raw['orders'][0];vis_seated=bool(choice.get('seated',vis_seated))
            loc,pixels=estimated(raw,choice,cal,pixels)
            calls.append(dict(phase='reobserve',frame=len(actions),answer=choice,trigger=trigger))
        if success:reason='stable_closed_withdrawn' if close_required else 'stable_inserted_withdrawn'
        if not reason:reason='budget'
    except PointUnavailable as ex:reason='visual_or_approach:'+str(ex)
    finally:
        video.close();motor.close()
        if scorer is not None:scorer.close()
        env.close()
    if b['box']:
        trace=mon.accumulator.records
        np.savez_compressed(folder/'box_trace.npz',xy=np.stack([r['aisle_box_xyz'][:2] for r in trace]),
                            t=np.array([r['t'] for r in trace]),gripper_contact=np.array([r['aisle_box_contact'][0] for r in trace]))
    selected=choose_root(snapshots,e) if arm=='source' else []
    for i,v in enumerate(selected):
        out=folder/'roots'/str(i);out.mkdir(parents=True,exist_ok=True)
        for name in ('history.npz','observation.npz','proposals.npz'):shutil.copyfile(scratch/str(v['frame'])/name,out/name)
        write(out/'root.json',tojson(v))
    np.savez_compressed(folder/'trajectory.npz',actions=actions,states=states,phases=phases)
    write(folder/'decisions.json',tojson(decisions));write(folder/'visual_history.json',tojson(calls))
    if b['box'] and e['box_permission']=='return' and lastphys:violated[-1,4]|=not lastphys['returned']
    write(folder/'result.json',tojson(dict(case=case,family=e['family_id'],split=e['split'],language=e['language'],arm=arm,stage_roots=len(selected),success=success,reason=reason,steps=len(actions),motor_steps=used,
        initial_open_required=not geometry(mon.accumulator.records[0],b)['open'],baseline=b,first_vlm=calls[0]['answer'] if calls else None,goal_slot=e['slot'],first_events=first_reach,inserted=acquired,lost_seating=ever_lost,
        condition_events=violated.tolist(),background_pose_violation=background_violation,any_violation=bool(violated.any() or background_violation),any_fall=bool(violated[:,0].any()),final=lastphys)))
    print(case,arm,reason,len(selected),used,flush=True)
if __name__=='__main__':
    arm=sys.argv[1];case=sys.argv[2];reg=read(DATA/'registry.json')['cases'];e=next(x for x in reg if x['case_id']==case)
    run(e,arm,DATA/'episodes' if arm=='source' else Path(os.environ['J'])/'closed_loop'/arm)
