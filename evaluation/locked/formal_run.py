"""Real API validation pilot. Key and API transport live on the Mac, physics and motor on the VM."""
import argparse
import base64
from collections import Counter,deque
import json
import os
from pathlib import Path
import sys
import time
import traceback
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from benchmark import resolve_entry
from episode import Guide, brief, movie, tojson, PC, IC, CFG, Handoff
from gap_overhead import held_hover
from grasp_xy import project_horizontal
from live_input import build, estimated
from markerless_crops import capture_wrist_rig
from residual_motion_correction import ResidualPolicy, make_input
from policy_io import ActorClient, prepare_observation, sample_seed, SETTLE_ACTION
from scenes_f import setup, write, IDS
from shared_pick import PointUnavailable, camera_calibration
from visual import image_at
PREDICATES=("upright","keep_position","keep_order","keep_seated","return_to_origin")
from endpoints import Endpoints
from real_faces import style_entry
from work_orders import VERSION,active_order

MODEL='gpt-6.2-astra'
class Finished(Exception):pass
class Technical(Exception):pass

def now():return time.perf_counter()

def visual(folder,env,obs,instruction,history,previous,hand,transport_help=False):
    folder.mkdir()
    for name,cam in [('fixed','agentview'),('wrist','robot0_eye_in_hand')]:
        Image.fromarray(image_at(env,cam)).save(folder/(name+'.png'))
    if previous is not None:Image.fromarray(previous).save(folder/'previous.png')
    req=dict(kind='live' if history else 'reset',orders=[instruction],history=history,
             hand=dict(measured_gripper_qpos=obs['robot0_gripper_qpos'].tolist(),**hand),
             coordinates='Return points on the 768 by 768 fixed image; origin top left.')
    if transport_help and history:
        req['carry_guidance']='Relocate the instructed gap from its two top faces. During transport the hand tracks its midpoint. If obstructed choose bypass and give a clear intermediate stop on the tabletop plane, or inspect if no route is visible.'
        if history[-1]['trigger']=='open_request_during_carry':
            req['help_request']='The motor proposed opening in transit. That action was withheld and physics paused. Inspect both current views. If still carrying, give the next waypoint and a keep-closed prompt. Choose insert only when ready to approach the gap for placement. If the tile is lost, choose the appropriate recovery or inspect.'
    write(folder/'request.json',req)
    imgs={p.name:base64.b64encode(p.read_bytes()).decode() for p in sorted(folder.glob('*.png'))}
    print('VLM_PACKET '+json.dumps(dict(request=req,images=imgs)),flush=True)
    wire=sys.stdin.readline()
    if not wire:raise Technical('observer_bridge_disconnected')
    msg=json.loads(wire)
    write(folder/'api_receipt.json',msg['receipt'])
    if 'answer' not in msg:
        error=msg.get('error','missing_answer')
        if error.startswith('invalid_response_'):raise Finished('observer_invalid_output_'+error)
        raise Technical('api_'+error)
    write(folder/'response.json',msg['answer'])
    return msg['answer'],msg['receipt']

def run(case,output,arm=None,transport_help=False):
    if transport_help and arm!='B':raise ValueError('Carry guidance is registered only for B')
    split='test' if case.startswith('org1-test-') else 'validation'
    if split=='test' and not arm:raise ValueError('Expected frozen test arm')
    if arm and case not in json.loads((Path(__file__).parent/'protocol/locked.json').read_text())[split]:
        raise ValueError('Unregistered case')
    _,e=resolve_entry(split,case)
    base=Path(os.environ['ORGANIZED_ROOT']);out=output/case
    out.mkdir(parents=True,exist_ok=False)
    e=style_entry(active_order(e));env,obs,mon,spec=setup(e)
    actor=ActorClient('ws://127.0.0.1:8036', adapter=arm == 'A-FT')
    scorer=None
    if arm=='B':
        from dual_rank import Client
        scorer=Client()
    elif arm is None:raise ValueError('Select A, B, C or D')
    residual=ResidualPolicy.load(base/'weights/residual_motion_correction/outcome-linear8.npz') if arm not in ('A', 'A-FT') else None
    ctrl=env.robots[0].controller
    limits=dict(use_delta=bool(ctrl.use_delta),input_min_xy=ctrl.input_min[:2],input_max_xy=ctrl.input_max[:2],
                output_min_xy_m=ctrl.output_min[:2],output_max_xy_m=ctrl.output_max[:2])
    for _ in range(10):obs,*_=env.step(SETTLE_ACTION.tolist())
    with np.load(base/e['reset'],allow_pickle=False) as z:
        initial=z['state']
    # Keep the controller produced by the same ten settle controls. Apply the shared physical snapshot.
    if not np.allclose(env.get_sim_state(),initial,atol=1e-7,rtol=0):
        raise Technical('settled_controller_state_differs_from_registered_fixture')
    obs=env.set_init_state(initial)
    start_sim=float(env.sim.data.time);start_wall=now()
    write(out/'run.json',dict(case=case,family=e['family_id'],split=split,instruction=e['language'],
        end_condition=e['end_condition'],reset=e['reset'],appearance='ivory-jade-v1',task_version=VERSION,organized='a2b994b',
        arm=('D' if transport_help else arm),variant='transport_help_v1' if transport_help else 'original',actor=actor.metadata,critic=scorer.metadata if scorer else None,lambda_m=scorer.lambda_m if scorer else None,
        residual='outcome-linear8.npz' if residual else None,api_model=MODEL if arm not in ('A', 'A-FT') else None,
        effort='high' if arm not in ('A', 'A-FT') else None,motor_candidates=1 if arm=='A' else 4,
        motor_cap=240,active_control_cap=1000,observer_queries_max=9,physics_hz=500,control_hz=20))
    hist=deque([brief(obs)],maxlen=6);cal=camera_calibration(env);rig=capture_wrist_rig(env,obs)
    score=Endpoints(env,mon,spec,e)
    video=imageio.get_writer(str(out/'dual.mp4'),fps=20,codec='libx264',macro_block_size=1)
    video.append_data(movie(obs))
    events=(out/'latency.jsonl').open('w',buffering=1)
    decisions=(out/'decisions.jsonl').open('w',buffering=1)
    trace=(out/'measured_steps.jsonl').open('w',buffering=1)
    steps=[];phases=[];previous=None;history=[];pixels=None;motor_used=0;query=0;rounds=0
    earlier_pad=None;earlier_t=None;last_target=None;technical=None;term='observer_budget'
    first_action=None
    last_help_frame=None
    help_events=[]
    sensor_window=deque(maxlen=20)
    def read_hand():
        pads=env.sim.data.geom_xpos[score.pad_ids]
        return (float((pads.mean(0)[2]-cal['table_xyz'][2])*1000),
                float(np.linalg.norm(pads[0]-pads[1])*1000))
    def duration(name,t,**extra):
        events.write(json.dumps(tojson(dict(component=name,offset_s=t-start_wall,seconds=now()-t,frame=len(steps),**extra)))+'\n')
    def advance(cmd,phase,tail=False):
        nonlocal obs,first_action
        if not tail and len(steps)>=1000:raise Finished('common_control_budget')
        if first_action is None:first_action=now()-start_wall
        offset=len(mon.accumulator.records)
        tick=now();obs,*_=env.step(np.asarray(cmd).tolist())
        duration('sim_step',tick)
        tick=now();hist.append(brief(obs));video.append_data(movie(obs));steps.append(np.array(cmd));phases.append(phase)
        score.update(env,offset,len(steps),phase)
        h,gap=read_hand();sensor_window.append((h,gap))
        trace.write(json.dumps(tojson(dict(frame=len(steps),height_mm=h,aperture_mm=gap,
            stage=phase,**score.final)))+'\n')
        duration('capture_and_score',tick)
    try:
        if arm in ('A', 'A-FT'):
            while motor_used<240:
                query+=1
                seed=sample_seed(e['seed'],query,1)
                observation=prepare_observation(obs,e['language']);t=now()
                chunk=actor.infer(observation,seed)[0]
                duration('pi05_k1',t,candidates=1)
                frame=len(steps)
                for action in chunk[:min(5,240-motor_used)]:
                    advance(action,'native_fixed_order');motor_used+=1
                decisions.write(json.dumps(tojson(dict(stage='native_fixed_order',frame=frame,seeds=[seed],
                    chosen=0,raw_prefixes=[chunk[:5]],executed=chunk[:5])))+'\n')
            raise Finished('motor_budget')
        for k in range(9):
            if motor_used>=240:raise Finished('motor_budget')
            rounds+=1;vis_start=now()
            h,opening=read_hand()
            hand=dict(pad_midpoint_height_above_table_mm=round(h,1),pad_separation_mm=round(opening,1),
                measured_history_s=len(sensor_window)/20,
                minimum_height_in_window_mm=round(min(z[0] for z in sensor_window),1) if sensor_window else None,
                minimum_separation_in_window_mm=round(min(z[1] for z in sensor_window),1) if sensor_window else None)
            try:raw,receipt=visual(out/('visual_%02d'%k),env,obs,e['language'],history,previous,hand,transport_help)
            finally:duration('vlm_roundtrip',vis_start)
            previous=movie(obs).copy()
            c=raw['orders'][0];stage=c['stage'];held=bool(c.get('held'));seated=bool(c.get('seated'))
            if help_events and help_events[-1].get('reply_stage') is None:
                help_events[-1].update(reply_stage=stage,reply_observation=k)
            if stage=='done':raise Finished('vlm_done')
            if stage=='inspect' or c.get('pair') is None:raise Finished('visual_abstention')
            loc,pixels=estimated(raw,c,cal,pixels)
            if loc.get('goal_world_estimate') is None:raise PointUnavailable('gap_not_visible')
            guide=Guide(env,c,loc,cal);key=(stage,c.get('target'))
            if stage=='insert' and last_target!=key and held:
                for cmd,ph in held_hover(guide.robot,np.asarray(guide.gap),PC['held_hover']):advance(cmd,ph)
            elif stage in ('open','pick','park','return') and key!=last_target and not held:
                if guide.contact is None:raise PointUnavailable('missing_contact')
                used=Counter()
                while True:
                    cmd=guide.robot.command()
                    if cmd is None:break
                    if used[guide.robot.phase]>=CFG.max_steps:raise Finished('preposition_timeout_'+guide.robot.phase)
                    advance(cmd,'visual_preposition');used[guide.robot.phase]+=1
            if key!=last_target:earlier_pad=earlier_t=None
            last_target=key
            local=0;limit=60 if stage=='pick' else 30;trigger='observation_interval'
            while local<limit and motor_used<240:
                query+=1;seeds=[sample_seed(e['seed'],query,i) for i in range(1,5)]
                observation=prepare_observation(obs,c['prompt']);t=now()
                proposals=np.stack([actor.infer(observation,seed)[0] for seed in seeds])
                duration('pi05_k4',t,candidates=4)
                order=dict(chosen=0,prediction_m=None,q_any=None)
                if scorer:
                    t=now()
                    language=e['language'].lower();seen_box='amber' in language
                    box_mode=('return' if 'return it' in language else 'fixed') if seen_box else 'none'
                    arrays=build([hist[0],hist[-1]],loc,cal,rig,c,seen_box,box_mode,seated,proposals[:,:5])
                    ids=IDS+(['box'] if seen_box else [])
                    arrays['predicate_active']=np.asarray([[p in c['protect'].get(n,[]) for p in PREDICATES]
                                                           for n in ids],dtype=bool)
                    arrays['active_mask']=arrays['predicate_active'][:,0].copy()
                    duration('critic_preprocessing',t)
                    t=now();order=scorer.score(arrays,stage);duration('critic_rank',t)
                chosen=order['chosen'];frame=len(steps);logs=[]
                for a in proposals[chosen,:min(5,limit-local,240-motor_used)]:
                    t=now()
                    carrying=transport_help and stage in ('transport','bypass')
                    if carrying and a[6]<0:
                        trigger='open_request_during_carry'
                        if last_help_frame==len(steps):trigger='repeated_open_without_motion'
                        last_help_frame=len(steps)
                        help_events.append(dict(frame=len(steps),observation=k,stage=stage,
                            proposed_gripper=float(a[6]),chosen=chosen,trigger=trigger,
                            pad_height_mm=read_hand()[0],aperture_mm=read_hand()[1]))
                        break
                    try:guide.action(a)
                    except Handoff:
                        trigger='measured_release';break
                    target=None
                    if stage=='pick' and guide.corr.active:target=guide.contact
                    elif stage=='insert' and guide.insert.phase=='place':target=np.asarray(guide.gap)+[0.,0.,.040]
                    elif stage in ('open','park','return'):
                        # Use only the current visual contact/waypoint. Sweeping is performed by the motor.
                        target=guide.stop if held and guide.stop is not None else guide.contact
                    pad,width=guide.robot.pad_pose();ts=float(env.sim.data.time);cmd=a
                    tracking=None
                    if carrying:
                        target=guide.gap if stage=='transport' else guide.stop
                        if target is not None:
                            target=np.asarray(target)
                            cmd,changed=project_horizontal(a,pad[:2],target[:2],ctrl,
                                IC['placement_radius_m'],IC['max_horizontal_command_m'])
                            tracking=dict(kind='gap' if stage=='transport' else 'bypass_waypoint',
                                error_mm=float(np.linalg.norm(pad[:2]-target[:2])*1000),modified=bool(changed))
                    elif target is not None:
                        x=make_input(pad,target,a,ts,earlier_pad,earlier_t)
                        cmd,diag=residual.apply(a,x,limits,.025)
                    earlier_pad,earlier_t=pad.copy(),ts
                    duration('residual_motion_correction_and_control',t)
                    logs.append(dict(native=a.tolist(),applied=cmd.tolist(),visual_target=None if target is None else target.tolist(),tracking=tracking))
                    advance(cmd,stage);motor_used+=1;local+=1
                decisions.write(json.dumps(tojson(dict(stage=stage,frame=frame,seeds=seeds,chosen=chosen,
                    raw_prefixes=proposals[:,:5],progress_m=order['prediction_m'],risk=order['q_any'],executed=logs)))+'\n')
                if trigger=='repeated_open_without_motion':raise Finished(trigger)
                if trigger in ('measured_release','open_request_during_carry'):break
                if stage=='pick' and guide.corr.closed and guide.corr.reached_low and pad[2]>guide.contact[2]+.035:
                    trigger='hand_rose_after_close';break
            history.append(dict(stage=stage,permitted=c.get('permitted'),upright=c.get('upright'),reason=c['reason'],
                           motor_prompt=c['prompt'],trigger=trigger,executed_motor_steps=local))
            if k==8 and trigger=='open_request_during_carry':raise Finished('help_budget_exhausted')
    except (Finished,PointUnavailable) as exc:term=str(exc)
    except Exception as exc:
        technical=type(exc).__name__+': '+str(exc);term='technical_incomplete'
        (out/'error.txt').write_text(traceback.format_exc())
    if technical is None:
        grip=steps[-1][6] if steps else -1.
        for _ in range(20):advance(np.r_[np.zeros(6),grip],'terminal_hold',True)
    elapsed=now()-start_wall
    video.close();events.close();decisions.close();trace.close()
    result=dict(case=case,family=e['family_id'],arm=('D' if transport_help else arm),split=split,technical=technical,termination=term,
                measured=score.result(),steps=len(steps),motor_steps=motor_used,decisions=query,observer_calls=rounds,
                sim_seconds=float(env.sim.data.time)-start_sim,wall_seconds=elapsed,first_action_s=first_action,carry_open_events=help_events,
                timer_boundary='after settled reset through last control/observation, includes observer RPC; excludes loading and final encoding flush')
    write(out/'result.json',tojson(result))
    np.savez_compressed(out/'trajectory.npz',actions=np.asarray(steps),phases=phases)
    print('EPISODE_RESULT '+json.dumps(tojson(result)),flush=True)
    if arm=='B':scorer.close()
    actor.close();env.close()
    return int(technical is not None)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=('A','A-FT','B','C'))
    p.add_argument('--transport-help',action='store_true')
    a=p.parse_args()
    early_stop=False
    if a.case.startswith('org1-test-'):
        from datetime import datetime, timezone
        deadline=Path(__file__).parent/'test_window_end.txt'
        if deadline.is_file():
            remaining=(datetime.fromisoformat(deadline.read_text().strip().replace('Z','+00:00'))-datetime.now(timezone.utc)).total_seconds()
            early_stop=0<=remaining<(260 if a.arm=='A' else 1050)
    if early_stop or (a.out/'.hold_new_episodes').exists():
        print('DEFERRED_BEFORE_RESET: waiting for the next VM window',flush=True)
        sys.exit(75)
    sys.exit(run(a.case,a.out,a.arm,a.transport_help))
