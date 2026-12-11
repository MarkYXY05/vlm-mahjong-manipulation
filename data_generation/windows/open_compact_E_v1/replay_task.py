"""Replay an archived source through the public sequential task until terminal."""
import argparse
import json
from pathlib import Path

import numpy as np

from layouts import P
from replay_rgb import cached_cameras, restore_cameras
from row_task import RowTask


def verify(layout, directory):
    folder = directory / "families" / layout["family"]
    with np.load(folder / "source.npz", allow_pickle=False) as archive:
        actions = archive["actions"]
        states = archive["states"]
    task = RowTask(layout, directory)
    cameras = None
    try:
        observation = task.reset()
        np.testing.assert_array_equal(task.env.get_sim_state(), states[0])
        # This replay uses archived actions and physical criteria. No component consumes RGB.
        cameras = cached_cameras(task.env, observation)
        for index, action in enumerate(actions, 1):
            _, reward, done, info = task.step(action)
            np.testing.assert_array_equal(task.env.get_sim_state(), states[index])
            if done:
                events = info["events"]
                if not (info["success"] and reward == 1 and 0 < events["open"] < events["insert"] < events["close"] == index):
                    raise ValueError((layout["family"], index, info))
                return dict(family=layout["family"], split=layout["split"], exact_action_steps=index,
                            source_action_steps=len(actions), events=events, success=True)
        raise ValueError((layout["family"], "archive exhausted before a complete task"))
    finally:
        if cameras is not None:
            restore_cameras(task.env, cameras)
        task.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    registry = json.loads((P / "protocol.json").read_text())["families"]
    result = verify(next(e for e in registry if e["family"] == args.family), P)
    payload = json.dumps(result, indent=2) + "\n"
    if args.out is None:
        print(payload, end="")
    else:
        args.out.write_text(payload)
