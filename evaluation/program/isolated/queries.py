"""Copy-only, opaque request spool. The model bridge never receives private runner state."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import time
import uuid

from sensors import read_json, write_json


HERE = Path(__file__).resolve().parent
OUT = Path("/out")


def prompt_for(order, state, decisions, actions, review_steps=()):
    sections = [(HERE / "interface.txt").read_text()]
    dialect = HERE / "program_language.txt"
    if dialect.is_file():
        sections.append(dialect.read_text())
    sections.extend(["Work order: " + order,
                     "Current public robot state: " + json.dumps(state, separators=(",", ":")),
                     "Images in order: current fixed table camera, then current wrist camera."])
    if decisions:
        if review_steps:
            later = [tick for tick in review_steps if tick > state["step"]]
            sections.append("Your remaining scheduled review ticks after this decision: " +
                            (", ".join(str(tick) for tick in later) if later else "none") + ".")
        sections.append("Scheduled observation. Simulation is paused. You may keep your current program "
                        "by replying KEEP on its own line after your visual notes, or return one full "
                        "replacement function/program in a fenced Python block to execute from the current "
                        "pose. Preserve useful estimates yourself; installed replacements start with fresh "
                        "globals. You can choose new actions and a new plan.")
        sections.append("Your previous decisions and observations in this episode follow.")
        for item in decisions:
            sections.append("At tick %d (%s):\n%s" % (item["step"], item["decision"], item["response"]))
        sections.append("Your sampled action history (after each indicated tick) follows. It includes "
                        "every attempt marker, every tenth tick and the most recent tick. Each line gives "
                        "[tick, applied public request, measured pad midpoint, measured pad width].")
        for row in actions:
            if row["step"] % 10 == 0 or row["step"] == len(actions) or row["request"].get("intent"):
                sections.append(json.dumps([row["step"], row["request"],
                                            [round(v, 4) for v in row["tcp_after"]],
                                            round(row["width_after"], 4)], separators=(",", ":")))
    return "\n\n".join(sections) + "\n"


def publish(dest, robot, obs, state, order, decisions, actions, review_steps=()):
    dest.mkdir(parents=True, exist_ok=True)
    request_info = dest / "request.json"
    if request_info.exists():
        saved = read_json(dest / "state.json")
        if saved != state:
            raise RuntimeError("Saved query does not match the public observation state on resume")
        if (dest / "prompt.txt").read_text() != prompt_for(order, state, decisions, actions, review_steps):
            raise RuntimeError("Saved query does not match the episode's public decision and action history")
        previous = OUT / ".requests" / read_json(request_info)["token"]
        receipt = previous / "model_call.json"
        if receipt.is_file() and not (previous/"response.txt").exists():
            past = read_json(receipt)
            if past.get("error") or past.get("status") in ("error","failed"):
                attempt = dest / "service_interruptions" / previous.name
                attempt.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(receipt, attempt / "model_call.json")
                request_info.replace(attempt / "request.json")
    if not request_info.exists():
        if not (dest / "prompt.txt").is_file():
            robot.query_pictures(obs, dest)
            write_json(dest / "state.json", state)
            (dest / "prompt.txt").write_text(prompt_for(order, state, decisions, actions, review_steps))
        token = uuid.uuid4().hex
        queue = OUT / ".requests" / token
        queue.mkdir(parents=True)
        for name in ("prompt.txt", "fixed.png", "wrist.png"):
            shutil.copyfile(dest / name, queue / name)
        write_json(request_info, dict(token=token, step=state["step"],
                                      published=datetime.now(timezone.utc).isoformat()))
    info = read_json(request_info)
    queue = OUT / ".requests" / info["token"]
    (queue / "ready").touch(exist_ok=True)
    return queue


def call_model(dest, robot, obs, state, order, decisions, actions, review_steps=()):
    queue = publish(dest, robot, obs, state, order, decisions, actions, review_steps)
    if not (dest / "response.txt").exists():
        while not (queue / "response.txt").is_file():
            receipt = queue / "model_call.json"
            if receipt.exists():
                result = read_json(receipt)
                if result.get("error") or result.get("status") in ("error", "failed"):
                    shutil.copyfile(receipt, dest / "model_call.json")
                    raise RuntimeError("Model service interrupted at request " + queue.name)
            time.sleep(.5)
        for name in ("model_call.json", "events.jsonl", "response.txt"):
            if (queue / name).is_file():
                shutil.copyfile(queue / name, dest / name)
    raw = (dest / "response.txt").read_text()
    block = re.search(r"^```(?:python|py)?[ \t]*\r?\n(.*?)^```[ \t]*$", raw, re.M | re.S | re.I)
    if block:
        code = block.group(1)
        decision = "replace" if decisions else "initial"
    elif decisions and re.search(r"^KEEP[.!]?$", raw.strip(), re.M | re.I):
        code = None
        decision = "keep"
    else:
        code = raw  # the worker records malformed output as a program failure
        decision = "replace" if decisions else "initial"
    if code is not None:
        (dest / "program.py").write_text(code)
    event = dict(step=state["step"], decision=decision)
    write_json(dest / "decision.json", event)
    return code, dict(event, response=raw)
