"""Train the A-FT LoRA motor with the released LIBERO weights and recorded commands."""

import argparse
from dataclasses import replace
from pathlib import Path
import runpy
import subprocess
from unittest.mock import patch

from motor_data import HORIZON, MotorDataset

OPENPI_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
BASE = "gs://openpi-assets/checkpoints/pi05_libero"
DATASET_ID = "local/mahjong-aft"


class EqualSourceMix:
    """Give E teachers and natural branch windows equal weight in a shuffled epoch."""

    def __init__(self, data):
        self.data = data
        self.counts = (data.n_teacher, len(data.branches))
        if min(self.counts) == 0:
            raise ValueError("Both recorded sources are required for the combined recipe.")

    def __len__(self):
        return 2 * max(self.counts)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        position, source = divmod(index, 2)
        offset = self.data.n_teacher if source else 0
        return self.data[offset + position % self.counts[source]]


def make_config(checkpoint, output, exp_name, steps, batch_size, resume=False):
    """Use the same model configuration when restoring the resulting checkpoint."""
    from flax import nnx
    from openpi.shared import nnx_utils
    from openpi.training import config, optimizer, weight_loaders

    libero = config.get_config("pi05_libero")
    model = replace(libero.model, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    assets = checkpoint / "assets"
    asset_id = libero.data.repo_id
    if not (assets / asset_id / "norm_stats.json").is_file():
        raise FileNotFoundError(f"Released LIBERO normalization is missing under {assets / asset_id}")
    if not (checkpoint / "params").is_dir():
        raise FileNotFoundError(f"Released LIBERO weights are missing under {checkpoint}")
    data = replace(
        libero.data, repo_id=DATASET_ID,
        assets=config.AssetsConfig(assets_dir=str(assets), asset_id=asset_id),
        base_config=replace(libero.data.base_config, prompt_from_task=False),
    )
    return replace(
        libero, name="pi05_mahjong_lora", exp_name=exp_name, model=model, data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(str(checkpoint / "params")),
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lora.*")), ema_decay=None,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=max(1, steps // 20), peak_lr=5e-5, decay_steps=steps, decay_lr=5e-6,
        ),
        optimizer=optimizer.AdamW(weight_decay=0.01, clip_gradient_norm=1.0),
        seed=1203, batch_size=batch_size, num_workers=0, num_train_steps=steps,
        checkpoint_base_dir=str(output.resolve()), save_interval=min(steps, 1000), keep_period=1000,
        log_interval=min(10, steps), resume=resume, wandb_enabled=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi", type=Path, required=True, help="Pinned OpenPI source checkout")
    parser.add_argument("--cache", type=Path, help="Prepared E teacher image cache")
    parser.add_argument("--source", choices=("combined", "branches"), default="combined")
    parser.add_argument("--base", default=BASE, help="Released pi05_libero root, either GCS or local")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint directory on persistent storage")
    parser.add_argument("--exp", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 2 or args.batch_size < 1:
        parser.error("Set at least two steps and a positive batch size.")

    import jax
    import openpi
    from openpi.shared import download
    from openpi.training import data_loader

    root = args.openpi.resolve()
    installed = Path(openpi.__file__).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != OPENPI_REVISION or not installed.is_relative_to(root):
        raise RuntimeError(f"Install the pinned OpenPI checkout with uv pip install -e . in {root}.")
    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("JAX must expose the training VM's GPU.")

    raw = MotorDataset(cache=args.cache, source=args.source)
    dataset = EqualSourceMix(raw) if args.source == "combined" else raw
    print(f"Fitting {raw.n_teacher} teacher windows and {len(raw.branches)} natural branch windows.", flush=True)
    checkpoint = download.maybe_download(args.base, gs={"token": "anon"})
    cfg = make_config(checkpoint, args.output, args.exp, args.steps, args.batch_size, args.resume)

    def training_records(data_config, action_horizon, model_config):
        if data_config.repo_id != DATASET_ID or action_horizon != HORIZON:
            raise ValueError("This reader supports the 10-step mahjong motor configuration.")
        return dataset

    # Supply the local, pre-chunked samples at the same boundary as a LeRobot dataset.
    # OpenPI performs the LIBERO repack, normalization, padding, tokenization and training.
    train = runpy.run_path(str(root / "scripts" / "train.py"))["main"]
    with patch.object(data_loader, "create_torch_dataset", training_records):
        train(cfg)


if __name__ == "__main__":
    main()
