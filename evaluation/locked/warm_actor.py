"""Warm the reloaded policy with a neutral image before any timed work order."""
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from policy_io import ActorClient, MODEL_KEYS


def main():
    client = ActorClient("ws://127.0.0.1:8036")
    try:
        observation = {key: np.zeros((224, 224, 3), dtype=np.uint8) for key in MODEL_KEYS}
        observation["observation/state"] = np.zeros(8, dtype=np.float32)
        observation["prompt"] = "Pick up the upright tile."
        start = monotonic()
        actions, *_ = client.infer(observation, 0)
        record = {"seconds": monotonic() - start, "action_shape": list(actions.shape),
                  "input": "zero RGB and proprioception, no simulator or work order",
                  "metadata": client.metadata}
    finally:
        client.close()
    path = Path(os.environ["J"]) / "continuation" / "warmup.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
