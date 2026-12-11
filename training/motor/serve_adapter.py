"""Serve the fitted LoRA checkpoint with frozen A's deterministic flow-noise API."""
import argparse
import json
import logging
from pathlib import Path
import sys
from unittest.mock import patch

from flax import traverse_util
from openpi.models import model as openpi_model

import jax
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "training/motor"))
sys.path.insert(0, str(root / "src/mahjong_steering/two_slot/runtime"))
from train_motor import make_config, OPENPI_REVISION
from openpi_actor import SeededPolicy

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--batch-size", type=int, required=True)
parser.add_argument("--base", type=Path, help="Local pi05_libero checkpoint with params/ and assets/")
parser.add_argument("--steps", type=int, required=True)
args = parser.parse_args()
checkpoint = args.checkpoint.resolve()
from openpi.shared import download

base = args.base or download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero", gs={"token": "anon"})
cfg = make_config(base, root / "checkpoints", checkpoint.parent.name, args.steps, args.batch_size)
logging.basicConfig(level=logging.INFO)
devices = jax.devices("gpu")
checkpoint_restore = openpi_model.restore_params


def restore_with_base(path, **kwargs):
    assert Path(path).resolve() == checkpoint / "params"
    frozen = traverse_util.flatten_dict(checkpoint_restore(base / "params", **kwargs))
    adapters = traverse_util.flatten_dict(checkpoint_restore(path, **kwargs))
    assert adapters and all("lora" in "/".join(key) for key in adapters)
    assert set(frozen).isdisjoint(adapters)
    print(f"Loaded {len(adapters)} adapter tensors with the released base.", flush=True)
    return traverse_util.unflatten_dict(frozen | adapters)


with patch.object(openpi_model, "restore_params", restore_with_base):
    model = policy_config.create_trained_policy(cfg, checkpoint)
metadata = dict(
    model="pi05_mahjong_lora", checkpoint=str(checkpoint), openpi_revision=OPENPI_REVISION,
    device=devices[0].device_kind, backend=devices[0].platform, jax_version=jax.__version__,
    horizon=cfg.model.action_horizon, noise_dim=cfg.model.action_dim, output_dim=7,
    noise_generator="numpy.PCG64/standard_normal/float32", critic_enabled=False,
    evaluated_as="A-FT", training_steps=args.steps, training_batch_size=args.batch_size,
    handoff_revision="23f2a9952ad987ec67964949cc6085e39bd2a8c0",
)
print(json.dumps(metadata), flush=True)
WebsocketPolicyServer(
    policy=SeededPolicy(model, cfg.model.action_horizon, cfg.model.action_dim),
    metadata=metadata, host="127.0.0.1", port=8036,
).serve_forever()
