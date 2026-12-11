"""Serve the frozen OpenPI LIBERO policy with explicit, repeatable flow noise."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


OPENPI_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_libero"
MODEL = "pi05_libero"


class SeededPolicy:
    def __init__(self, policy, horizon, action_dim):
        self.policy = policy
        self.shape = (horizon, action_dim)

    def infer(self, request):
        observation = dict(request)
        seed = int(observation.pop("flow_seed"))
        if not 0 <= seed < 2**63:
            raise ValueError("flow_seed must be a nonnegative signed 64-bit integer")
        rng = np.random.Generator(np.random.PCG64(seed))
        noise = rng.standard_normal(self.shape, dtype=np.float32)
        response = self.policy.infer(observation, noise=noise)
        actions = np.asarray(response["actions"])
        if actions.shape != (self.shape[0], 7) or not np.isfinite(actions).all():
            raise ValueError("Unexpected action values or shape from the LIBERO output transform")
        return {"actions": actions, "flow_seed": seed, "flow_noise": noise}


def main():
    import jax
    import openpi
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.shared import download
    from openpi.training import config

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8036)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    source = Path(openpi.__path__[0]).resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != OPENPI_REVISION:
        raise ValueError(f"OpenPI revision mismatch: {revision}")
    devices = jax.devices()
    if not devices or devices[0].platform != "gpu":
        raise RuntimeError(f"Expected a GCP GPU; JAX exposed {devices}")
    cfg = config.get_config(MODEL)
    checkpoint = download.maybe_download(CHECKPOINT, gs={"token": "anon"})
    if not (checkpoint / "params").is_dir():
        raise FileNotFoundError(f"JAX checkpoint parameters missing in {checkpoint}")
    actor = policy_config.create_trained_policy(cfg, checkpoint)
    meta = dict(
        model=MODEL, checkpoint=CHECKPOINT, openpi_revision=revision,
        device=devices[0].device_kind, backend=devices[0].platform, jax_version=jax.__version__,
        horizon=cfg.model.action_horizon, noise_dim=cfg.model.action_dim, output_dim=7,
        noise_generator="numpy.PCG64/standard_normal/float32", critic_enabled=False,
    )
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)
    WebsocketPolicyServer(
        policy=SeededPolicy(actor, cfg.model.action_horizon, cfg.model.action_dim),
        metadata=meta, host="127.0.0.1", port=args.port,
    ).serve_forever()


if __name__ == "__main__":
    main()
