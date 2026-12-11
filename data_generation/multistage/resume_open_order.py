"""Restore an interrupted opening source from its recorded controls and visual decisions."""
import json
import os
from pathlib import Path
import shutil

import numpy as np


def read(path):
    return json.loads(path.read_text())


def restore_open_order(old_batch, episode, entry, env, monitor, obs, history, extract_obs):
    old = Path(old_batch) / "episodes" / entry["case_id"]
    result = read(old / "result.json")
    events = read(old / "stage_events.json")
    if (result["termination"] != "runtime_error" or
            "ConnectionClosed" not in (result["error"] or "") or
            read(old / "entry.json") != entry):
        raise ValueError("Only a matching, externally interrupted source can resume")
    if not events or any(event["stage"] != "open" for event in events):
        raise ValueError("This recovery supports previously open-only source histories")
    with np.load(old / "trajectory.npz", allow_pickle=False) as data:
        trajectory = {key: list(data[key]) for key in ("actions","proposed","native_valid","phase")}
    frame = len(trajectory["actions"]) - 1
    if frame != result["controls"] or frame != events[-1]["frame"]:
        raise ValueError("The saved stage must start at the interruption frame")
    for action in trajectory["actions"][1:]:
        obs, _, _, _ = env.step(action.tolist())
        history.append(extract_obs(obs))
    row = monitor.accumulator.records[-1]
    with np.load(old / "physics.npz", allow_pickle=False) as physics:
        discrepancies = {}
        for key in ("positions", "quaternions", "eef_xyz", "t"):
            delta = float(np.max(np.abs(np.asarray(row[key]) - physics[key][-1])))
            discrepancies[key] = delta
            if not np.isfinite(delta) or delta > 1e-8:
                raise ValueError("Recorded source state could not be restored: "+key+" "+str(delta))
    # Small files use links on the existing disk. The interrupted video remains unmodified.
    def link(src,dst):
        try: os.link(src,dst)
        except OSError: shutil.copy2(src,dst)
    for name in ("queries", "vlm"):
        shutil.copytree(old / name, episode / name, copy_function=link)
    answers = [read(episode / event["vlm_folder"] / "response_raw.json") for event in events]
    proposals = sorted((old / "queries").glob("*.npz"))
    query = len(proposals)
    if proposals:
        with np.load(proposals[-1], allow_pickle=False) as q:
            if int(q["frame"]) == frame:
                query = int(proposals[-1].stem)
    prior = []
    for metadata in sorted((Path(old_batch) / "roots").glob(entry["case_id"]+"-*/root.json")):
        root = read(metadata)
        if root["stage_at_root"]=="open" and root["frame"] <= frame:
            prior.append(root["root_id"])
    receipt = dict(original_case=entry["case_id"], original_output=Path(old_batch).name,
                   saved_controls_applied=frame, next_query=query, previous_roots=prior,
                   restore_discrepancies=discrepancies, suffix_video_first_frame=frame,
                   source_of_prefix="original recorded actions; no new proposals or branch executions")
    (episode/"continuation.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return obs,trajectory,events,answers,prior,query
