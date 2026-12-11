"""Bounded residual motion corrections for the existing, visually grounded grasp corridor.

The model never observes tile truth or physical outcomes. Stage entry/exit belongs
to the caller's unchanged GraspCorridor. Do not apply the geometric projection
after this model. All checkpoints are NumPy archives with an explicit contract.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

SCHEMA = "grasp_residual_motion_correction_nov29_v1"
FEATURE_NAMES = ["pad_minus_vlm_x_m", "pad_minus_vlm_y_m", "pad_minus_vlm_z_m",
                 "pad_velocity_x_m_s", "pad_velocity_y_m_s",
                 "pi_command_x_native", "pi_command_y_native", "pi_gripper_native"]
CONVENTIONS = {
    "features": FEATURE_NAMES, "coordinates": "fixed native table/world axes",
    "sample_time": "immediately before executing this motor control step",
    "velocity": "current minus previous pre-action pad XY divided by actual elapsed seconds; first motor step zero",
    "target": "episode's visually localized incoming top; no simulator object position",
    "supervision": "same-step applied[:2] - proposed[:2], native controller input units",
    "action": "Add residual motion correction to the native planar command, cap its physical L2 norm, and clip the result to legal inputs.",
    "unchanged_channels": [2, 3, 4, 5, 6], "zero_residual": "exact raw proposed action passthrough",
    "stage": "caller preserves existing GraspCorridor activation/exit; no geometric projection after residual",
}


def make_input(pad_xyz, target_xyz, proposed7, time_s,
               previous_pad_xyz=None, previous_time_s=None):
    pad, target, proposed = (np.asarray(v, np.float64) for v in (pad_xyz, target_xyz, proposed7))
    if pad.shape != (3,) or target.shape != (3,) or proposed.shape != (7,):
        raise ValueError("Expected pad/target XYZ and proposed native action[7]")
    if (previous_pad_xyz is None) != (previous_time_s is None):
        raise ValueError("Previous pad and time must be supplied together")
    velocity = np.zeros(2)
    if previous_pad_xyz is not None:
        previous = np.asarray(previous_pad_xyz, np.float64)
        dt = float(time_s) - float(previous_time_s)
        if previous.shape != (3,) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Previous observation must precede the current control step")
        velocity = (pad[:2] - previous[:2]) / dt
    x = np.r_[pad - target, velocity, proposed[:2], proposed[6]]
    if not np.isfinite(x).all() or not np.isfinite(float(time_s)):
        raise ValueError("Nonfinite pre-action input")
    return x.astype(np.float32)


def controller_arrays(controller):
    if controller.get("use_delta") is not True:
        raise ValueError("Expected native delta OSC controller")
    keys = ("input_min_xy", "input_max_xy", "output_min_xy_m", "output_max_xy_m")
    lo, hi, outlo, outhi = [np.asarray(controller[k], np.float64) for k in keys]
    if any(v.shape != (2,) or not np.isfinite(v).all() for v in (lo, hi, outlo, outhi)):
        raise ValueError("Controller limits must be finite XY pairs")
    if np.any(hi <= lo) or np.any(outhi <= outlo):
        raise ValueError("Controller scales must be positive")
    return lo, hi, outlo, outhi


def bounded_action(proposed7, delta_xy_native, controller, max_correction_m):
    """Cap the residual in meters; never clip or otherwise change the other 5 axes."""
    proposed, delta = np.asarray(proposed7, np.float64), np.asarray(delta_xy_native, np.float64)
    if proposed.shape != (7,) or delta.shape != (2,) or not np.isfinite(np.r_[proposed, delta]).all():
        raise ValueError("Invalid proposed action or residual")
    cap = float(max_correction_m)
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("An explicit positive physical correction cap is required")
    lo, hi, outlo, outhi = controller_arrays(controller)
    scale = (outhi - outlo) / (hi - lo)
    requested_m = delta * scale
    norm = float(np.linalg.norm(requested_m))
    capped_m = requested_m * min(1., cap / max(norm, 1e-30))
    capped_native = capped_m / scale
    applied = proposed.copy()
    # Exact zero remains raw motor passthrough, including its ordinary controller clipping.
    if np.any(delta != 0):
        applied[:2] = np.clip(proposed[:2] + capped_native, lo, hi)
    actual_physical_delta = (np.clip(applied[:2], lo, hi)-np.clip(proposed[:2], lo, hi)) * scale
    return applied, {"requested_delta_native": delta.tolist(), "requested_delta_m": requested_m.tolist(),
                     "requested_norm_m": norm, "capped_delta_native": capped_native.tolist(),
                     "actual_delta_native": (applied[:2]-proposed[:2]).tolist(),
                     "effective_controller_delta_m": actual_physical_delta.tolist(),
                     "correction_capped": norm > cap, "max_correction_m": cap,
                     "native_bound_clipped": bool(np.any(applied[:2] != proposed[:2]+capped_native))}


class ResidualNet(nn.Module):
    """width=-1: constant; 0: linear; positive: two GELU hidden layers."""
    def __init__(self, width=512, visual=False):
        super().__init__()
        self.width, self.visual = int(width), bool(visual)
        if visual and width <= 0:
            raise ValueError("Visual C uses an MLP head")
        if visual:
            self.visual_projection = nn.Linear(1536, 32)
        input_dim = 40 if visual else 8
        if width == -1:
            self.bias = nn.Parameter(torch.zeros(2))
        elif width == 0:
            self.net = nn.Sequential(nn.Linear(input_dim, 2))
            nn.init.zeros_(self.net[0].weight); nn.init.zeros_(self.net[0].bias)
        elif width > 0:
            self.net = nn.Sequential(nn.Linear(input_dim, width), nn.GELU(),
                                     nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        else:
            raise ValueError("Invalid width")

    def forward(self, x, visual_features=None):
        if self.visual:
            if visual_features is None or visual_features.shape[-1] != 1536:
                raise ValueError("C requires four spatial DINOv2-S/14 patch pools (1536 values)")
            x = torch.cat((x, self.visual_projection(visual_features)), dim=-1)
        return self.bias.expand(x.shape[:-1]+(2,)) if self.width == -1 else self.net(x)

    def initialize_from_b(self, model):
        if not self.visual or model.visual or self.width != model.width:
            raise ValueError("C initialization needs matching-width B")
        with torch.no_grad():
            self.net[0].weight.zero_()
            self.net[0].weight[:, :8].copy_(model.net[0].weight)
            self.net[0].bias.copy_(model.net[0].bias)
            for j in (2, 4):
                self.net[j].load_state_dict(model.net[j].state_dict())


def save_checkpoint(path, model, mean, scale, metadata, visual_mean=None, visual_scale=None):
    path = Path(path)
    meta = dict(metadata, schema=SCHEMA, width=model.width, visual=model.visual,
                conventions=CONVENTIONS, trainable_parameters=sum(p.numel() for p in model.parameters()))
    arrays = {"metadata": np.array(json.dumps(meta, sort_keys=True, allow_nan=False)),
              "feature_mean": np.asarray(mean, np.float32), "feature_scale": np.asarray(scale, np.float32)}
    arrays.update({"parameter/"+name: value.detach().cpu().numpy() for name, value in model.state_dict().items()})
    if model.visual:
        arrays.update(visual_mean=np.asarray(visual_mean, np.float32), visual_scale=np.asarray(visual_scale, np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


class ResidualPolicy:
    @classmethod
    def load(cls, checkpoint, device="cpu"):
        obj = cls()
        with np.load(checkpoint, allow_pickle=False) as z:
            obj.metadata = json.loads(str(z["metadata"]))
            if obj.metadata["schema"] != SCHEMA or obj.metadata["conventions"] != CONVENTIONS:
                raise ValueError("Unexpected residual input/action contract")
            obj.model = ResidualNet(obj.metadata["width"], obj.metadata["visual"])
            state = {name: torch.from_numpy(z["parameter/"+name].copy()) for name in obj.model.state_dict()}
            obj.model.load_state_dict(state, strict=True)
            obj.mean = torch.tensor(z["feature_mean"], device=device)
            obj.scale = torch.tensor(z["feature_scale"], device=device)
            obj.visual_mean = torch.tensor(z["visual_mean"], device=device) if obj.model.visual else None
            obj.visual_scale = torch.tensor(z["visual_scale"], device=device) if obj.model.visual else None
        obj.model.to(device).eval().requires_grad_(False)
        return obj

    @torch.no_grad()
    def predict(self, x, visual_features=None):
        value = np.asarray(x, np.float32)
        if value.shape[-1] != 8 or not np.isfinite(value).all():
            raise ValueError("Expected finite 8D pre-action residual input")
        tensor = torch.as_tensor(value, device=self.mean.device)
        visual = None
        if self.model.visual:
            raw = np.asarray(visual_features, np.float32)
            if raw.shape != value.shape[:-1]+(1536,) or not np.isfinite(raw).all():
                raise ValueError("Expected matching genuine frozen visual features")
            visual = (torch.as_tensor(raw, device=self.mean.device)-self.visual_mean)/self.visual_scale
        return self.model((tensor-self.mean)/self.scale, visual).cpu().numpy()

    def apply(self, proposed7, x, controller, max_correction_m,
              visual_features=None, visual_frame_time_s=None, time_s=None):
        if self.model.visual:
            if time_s is None or visual_frame_time_s is None or visual_frame_time_s > time_s:
                raise ValueError("C requires a real, nonfuture wrist-frame timestamp")
        delta = self.predict(x, visual_features)
        applied, diagnostics = bounded_action(proposed7, delta, controller, max_correction_m)
        diagnostics.update(input=np.asarray(x).tolist(), model_schema=SCHEMA,
                           visual_frame_age_s=float(time_s-visual_frame_time_s) if self.model.visual else None)
        return applied, diagnostics
