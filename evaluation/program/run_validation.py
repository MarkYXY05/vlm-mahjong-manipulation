"""Paired subscription-only VLM programs using the shared fixtures and scoring endpoint."""
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
import argparse
import fcntl
import gc
import json
import multiprocessing
import os
import time
import traceback

import imageio.v2 as imageio
import numpy as np

from cohort import case_ids, read_locked
from control_worker import Program, ProgramError
from endpoints import Endpoints
from queries import call_model, publish
from real_faces import style_entry
from scenes_f import setup
from sensors import PublicRobot, read_json, write_json
from work_orders import active_order


ROOT = Path("/out")
SPLIT = os.environ.get("MAHJONG_EVAL_SPLIT", "validation")
CASES = case_ids(SPLIT)
REVIEWS = (100, 200)
CAP, TAIL = 1000, 20
SETTLE = [0., 0., 0., 0., 0., 0., -1.]


def utc():
    return datetime.now(timezone.utc).isoformat()


def elapsed_iso(a, b):
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()


def protocol():
    gate = read_json(ROOT/"development_receipt/gate.json")
    if not (gate["passed"] and gate["auth_mode"] == "chatgpt" and gate["model"] == "gpt-6.2-astra"
            and gate["reasoning"] == "high"):
        raise RuntimeError("The subscription development receipt must pass first")
    rows = read_locked(Path("/main") / f"{SPLIT}_locked.csv", SPLIT)
    config = dict(split=SPLIT, enrolled=list(CASES), source="organized-v1 a2b994b",
                  task_version="ivory-jade-insert-withdraw-v2", appearance="ivory-jade-v1",
                  scorer="closed_loop_eval_nov29/endpoints.py Endpoints.result()['as_instructed']",
                  model="gpt-6.2-astra", reasoning="high", auth_mode="chatgpt",
                  control_hz=20, physics_hz=500, active_step_cap=CAP, terminal_hold=TAIL,
                  reviews=list(REVIEWS), max_B_decisions=3, fixed_motor_policy_steps=0,
                  technical="Retain interrupted prefixes. Resume from the same fixture and saved decisions.",
                  replacement="A submitted replacement is attempted once. A valid first act return, including done, counts as loaded and executed. A failed program ends with the common hold.",
                  deployment="Raw clock begins just after applying the registered settled snapshot, before public sensor capture. Ends at the last physical capture and score, before encoder flush. In B the standalone clock adds the shared first response wait including its service queue. First action is the instant just before the first physical command, with a separate first active action column.",
                  accounting="Input includes cached input. Output includes reasoning. Actual upstream turns are deduplicated; standalone A and B each include the shared initial turn.")
    for name, obj in (("config.json",config),("enrollment.json",rows)):
        path=ROOT/name
        if path.exists() and read_json(path)!=obj: raise ValueError("Saved cohort configuration changed")
        if not path.exists(): write_json(path,obj)
    return rows


def start_scene(row):
    family = row["family_group"]
    fixture = Path("/fixtures")/family
    if row["reset"] != f"evaluation/fixtures/{SPLIT}/{family}/reset.npz":
        raise ValueError("Invalid fixture location")
    source = next(e for e in read_json(fixture/"orders.json") if e["case_id"] == row["case_id"])
    order = style_entry(active_order(source))
    if (order["language"],order["end_condition"],order["seed"],order["family_id"]) != (
            row["instruction"],"insert_withdraw",int(row["seed"]),family):
        raise ValueError("Main order and fixture disagree")
    env, obs, mon, spec = setup(order)
    try:
        for _ in range(10):
            obs, _, _, _ = env.step(SETTLE)
        with np.load(fixture/"reset.npz",allow_pickle=False) as archive:
            initial = archive["state"]
        if not np.allclose(env.get_sim_state(), initial, atol=1e-7, rtol=0):
            raise RuntimeError("Settled controller differs from the registered main fixture")
        obs = env.set_init_state(initial)
        env.env.ignore_done = True
        return env, obs, mon, spec, order
    except BaseException:
        env.close()
        raise


def previous_attempt(ep):
    files = [f for f in ep.iterdir() if f.is_file()]
    if files:
        saved = ep/"technical_attempts"/str(time.time_ns())
        saved.mkdir(parents=True)
        for f in files:
            f.rename(saved/f.name)


def stated_call(folder):
    receipt=read_json(folder/"model_call.json")
    attempt=receipt["attempts"][-1]
    if (receipt["status"],attempt["confirmed_model"],attempt["confirmed_effort"],attempt["auth_mode"]) != (
            "ok","gpt-6.2-astra","high","chatgpt"):
        raise RuntimeError("Model turn failed its confirmed subscription settings")
    info=read_json(folder/"request.json")
    return dict(token=info["token"], step=info["step"], duration_s=receipt["duration_s"],
                published_to_finished_s=elapsed_iso(info["published"], receipt["finished_at"]),
                usage=receipt["usage"])


def first_program(case, arm, robot, obs, state, order):
    initial=case/"initial"
    if arm == "A":
        queue=publish(initial,robot,obs,state,order,[],[],REVIEWS)
        cached=(initial/"response.txt").is_file() or (queue/"response.txt").is_file()
        source,decision=call_model(initial,robot,obs,state,order,[],[],REVIEWS)
    else:
        check=case/"B"/"initial_observation"
        check.mkdir(exist_ok=True)
        robot.query_pictures(obs,check)
        write_json(check/"state.json",state)
        if read_json(initial/"state.json") != state or any(
                (initial/n).read_bytes()!=(check/n).read_bytes() for n in ("fixed.png","wrist.png")):
            raise RuntimeError("Common first program requires identical public images and proprioception")
        source=(initial/"program.py").read_text()
        decision=dict(read_json(initial/"decision.json"),response=(initial/"response.txt").read_text())
        cached=True
    return source,decision,stated_call(initial),cached


def episode(case, arm, env, obs, mon, spec, order):
    ep=case/arm
    start_wall=time.monotonic()
    start_utc=utc()
    sim0=float(env.sim.data.time)
    robot=PublicRobot(env)
    score=Endpoints(env,mon,spec,order)
    grip=-1.
    state=robot.state(obs,0,0,grip)
    source,first,shared,cached=first_program(case,arm,robot,obs,state,order["language"])
    decisions=[first]
    operations=[]
    actions=[]
    first_action=first_active=None
    program=None
    active_replacement=None
    version=0
    term="active_control_budget"
    with ExitStack() as files:
        writer=files.enter_context(imageio.get_writer(str(ep/"dual.mp4"),fps=20,codec="libx264",
                               macro_block_size=1,output_params=["-threads","1","-crf","18"]))
        log=files.enter_context((ep/"actions.jsonl").open("w",buffering=1))
        measured=files.enter_context((ep/"measured_steps.jsonl").open("w",buffering=1))
        def capture():
            rgb=robot.rgb(obs)
            writer.append_data(np.concatenate((rgb["fixed"],rgb["wrist"]),axis=1))
            return rgb
        rgb=capture()
        def advance(request,hold=False):
            nonlocal obs,grip,state,rgb,first_action,first_active
            command=robot.action(request,state)
            old=state["tcp"]
            offset=len(mon.accumulator.records)
            if first_action is None: first_action=time.monotonic()-start_wall
            if not hold and first_active is None: first_active=time.monotonic()-start_wall
            obs,_,_,_=env.step(command.tolist())
            frame=len(actions)+1
            grip=float(command[-1])
            rgb=capture()
            state=robot.state(obs,frame,frame-version,grip)
            phase="terminal_hold" if hold else "generated_program"
            score.update(env,offset,frame,phase)
            row=dict(step=frame,request=request,applied=command.tolist(),terminal_hold=hold,
                     tcp_before=old,tcp_after=state["tcp"],width_after=state["width"])
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=log)
            print(json.dumps(dict(frame=frame,phase=phase,**score.final),separators=(",",":"),
                             default=lambda x:x.tolist(),allow_nan=False),file=measured)
            actions.append(row)
        try:
            program=Program(source)
            program.__enter__()
            for step in range(CAP):
                if arm=="B" and step in REVIEWS:
                    folder=ep/("review_%04d"%step)
                    new,decision=call_model(folder,robot,obs,state,order["language"],decisions,actions,REVIEWS)
                    decisions.append(decision)
                    event=dict(stated_call(folder),decision=decision["decision"],loaded=False,
                               executed=False,first_action_applied=False)
                    operations.append(event)
                    write_json(ep/"review_events.json",operations)
                    if new is not None:
                        program.close()
                        program=Program(new)
                        active_replacement=event
                        program.__enter__()
                        event["loaded"]=True
                        version=step
                        state["version_step"]=0
                request=program.act(state,rgb["fixed"],rgb["wrist"])
                if active_replacement is not None:
                    active_replacement["executed"]=True
                if request.get("done"):
                    term="self_reported_done"
                    break
                advance(request)
                if active_replacement is not None:
                    active_replacement["first_action_applied"]=True
                    active_replacement=None
        except ProgramError as exc:
            term="program_error"
            (ep/"program_error.txt").write_text(str(exc)+"\n")
        finally:
            if program is not None: program.close()
        active=len(actions)
        for _ in range(TAIL): advance({},True)
        wall=time.monotonic()-start_wall
    write_json(ep/"review_events.json",operations)
    credit=shared["published_to_finished_s"] if cached else 0.
    result=dict(case=case.name,family=order["family_id"],arm=arm,split=SPLIT,technical=None,
                fixture=order["reset"],end_condition=order["end_condition"],measured=score.result(),
                termination=term,active_steps=active,hold_steps=TAIL,steps=len(actions),
                sim_seconds=float(env.sim.data.time)-sim0,started_at=start_utc,finished_at=utc(),
                wall_actual_s=wall,wall_standalone_s=wall+credit,first_action_actual_s=first_action,
                first_action_standalone_s=first_action+credit,first_active_actual_s=first_active,
                first_active_standalone_s=None if first_active is None else first_active+credit,
                shared_initial=shared,initial_reused_in_this_attempt=cached,added_initial_wait_s=credit,
                reviews=len(operations),keeps=sum(op["decision"]=="keep" for op in operations),
                rewrite_attempts=sum(op["decision"]=="replace" for op in operations),
                rewrite_loaded=sum(op["loaded"] for op in operations),
                rewrite_executed=sum(op["executed"] for op in operations),
                rewrite_applied_action=sum(op["first_action_applied"] for op in operations))
    write_json(ep/"result.json",result)
    print("SEALED",case.name,arm,active,term,flush=True)


def run_pair(row):
    case=ROOT/"episodes"/row["case_id"]
    case.mkdir(parents=True,exist_ok=True)
    locks=Path("/tmp/pure_vlm_validation_locks")
    locks.mkdir(exist_ok=True)
    with (locks/case.name).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for arm in ("A","B"):
            ep=case/arm
            ep.mkdir(exist_ok=True)
            if (ep/"result.json").exists(): continue
            previous_attempt(ep)
            try:
                env,obs,mon,spec,order=start_scene(row)
                try:
                    episode(case,arm,env,obs,mon,spec,order)
                finally:
                    env.close()
                del env,obs,mon,spec
                gc.collect()
            except Exception:
                folder=case/"technical"
                folder.mkdir(exist_ok=True)
                write_json(folder/("%s-%d.json"%(arm,time.time_ns())),
                           dict(arm=arm,at=utc(),traceback=traceback.format_exc()))
                print("INTERRUPTED",case.name,arm,flush=True)
                return case.name
        with (case/"A/actions.jsonl").open() as a, (case/"B/actions.jsonl").open() as b:
            n=min(REVIEWS[0],read_json(case/"A/result.json")["active_steps"],read_json(case/"B/result.json")["active_steps"])
            equal=list(islice(a,n))==list(islice(b,n))
        write_json(case/"pair.json",dict(case=case.name,fixture=row["reset"],first_program="initial/program.py",
                   input_images_and_state_identical=True,commands_and_tcp_prefix_equal=equal,prefix_steps=n))
        if not equal: raise RuntimeError("Paired control prefix differs for "+case.name)
    return None


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--cases",nargs="+",choices=CASES)
    args=parser.parse_args()
    rows=[r for r in protocol() if not args.cases or r["case_id"] in args.cases]
    with multiprocessing.get_context("spawn").Pool(args.workers,maxtasksperchild=1) as pool:
        failures=[case for case in pool.imap_unordered(run_pair,rows,chunksize=1) if case]
    if failures: raise SystemExit("Technical interruptions: "+", ".join(failures))
