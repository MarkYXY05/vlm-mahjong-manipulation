"""Object-aware, action-conditioned critic; no simulator or pretrained download.

A batch contains B complete branch roots, K candidate prefixes, H pre-action
frames, V cameras and O tracked objects. Object order is not a learned identity.
Only the planned actions have future time indices; observations must be causal.
The caller owns tracking/cropping and declares its sensor permissions in the
training manifest. Exact simulator state is an explicitly separate oracle.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CriticConfig:
    goal_dim: int
    object_feature_dim: int
    role_dim: int = 3
    history_steps: int = 2
    num_views: int = 2
    prefix_steps: int = 5
    model_dim: int = 256
    layers: int = 3
    heads: int = 4
    observation_mode: str = "pixels"
    embedding_dim: int = 0
    language_embedding_dim: int = 0

    def __post_init__(self):
        for name in ("goal_dim", "role_dim", "history_steps", "num_views", "prefix_steps",
                     "model_dim", "layers", "heads"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(name + " must be a positive integer")
        if self.object_feature_dim < 0 or self.language_embedding_dim < 0:
            raise ValueError("Feature dimensions cannot be negative")
        if self.model_dim % self.heads:
            raise ValueError("model_dim must divide into heads")
        if self.observation_mode not in ("pixels", "frozen_embeddings"):
            raise ValueError("Unknown observation_mode")
        if self.observation_mode == "frozen_embeddings" and self.embedding_dim <= 0:
            raise ValueError("Frozen embeddings need an explicit dimension")
        if self.observation_mode == "pixels" and (self.embedding_dim or self.language_embedding_dim):
            raise ValueError("Pixel model cannot silently consume pretrained embeddings")

    def to_dict(self):
        return asdict(self)


def input_keys(config):
    keys = {"proprio", "goal", "object_features", "roles", "object_valid", "active_mask", "actions"}
    keys.update(("scene_rgb", "object_rgb") if config.observation_mode == "pixels"
                else ("scene_embeddings", "object_embeddings"))
    if config.language_embedding_dim:
        keys.add("language_embeddings")
    return keys


def validate_batch(x, c):
    if set(x) != input_keys(c):
        raise ValueError("Unexpected or missing input keys: " + str(set(x) ^ input_keys(c)))
    if any(not isinstance(value, torch.Tensor) for value in x.values()):
        raise ValueError("All inputs must be tensors")
    if x["actions"].ndim != 4 or x["object_valid"].ndim != 2:
        raise ValueError("Expected actions[B,K,L,7] and object_valid[B,O]")
    b, k, length, action_dim = x["actions"].shape
    o = x["object_valid"].shape[1]
    h, v = c.history_steps, c.num_views
    if not b or not k or not o or length != c.prefix_steps or action_dim != 7:
        raise ValueError("Empty batch or incorrect native prefix shape")
    shapes = {"proprio": (b, h, 8), "goal": (b, c.goal_dim),
              "object_features": (b, h, o, c.object_feature_dim), "roles": (b, o, c.role_dim),
              "object_valid": (b, o), "active_mask": (b, o)}
    if c.observation_mode == "frozen_embeddings":
        shapes.update(scene_embeddings=(b, h, v, c.embedding_dim),
                      object_embeddings=(b, h, o, v, c.embedding_dim))
    else:
        for key, prefix in (("scene_rgb", (b, h, v)), ("object_rgb", (b, h, o, v))):
            value = x[key]
            if value.ndim != len(prefix) + 3 or tuple(value.shape[:-3]) != prefix or value.shape[-3] != 3:
                raise ValueError(key + " must have leading root/history/object/view axes and RGB channels")
            if min(value.shape[-2:]) < 16 or bool(((value < 0) | (value > 1)).any()):
                raise ValueError(key + " must be finite RGB scaled to [0,1], at least 16 pixels")
    if c.language_embedding_dim:
        shapes["language_embeddings"] = (b, c.language_embedding_dim)
    for key, shape in shapes.items():
        if tuple(x[key].shape) != shape:
            raise ValueError(key + " shape must be " + str(shape))
    device = x["actions"].device
    for key, value in x.items():
        if value.device != device:
            raise ValueError("Input devices differ")
        if key in ("object_valid", "active_mask"):
            if value.dtype != torch.bool:
                raise ValueError(key + " must be boolean")
        elif not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError(key + " must contain finite floating point values")
        if "embeddings" in key and value.requires_grad:
            raise ValueError("Frozen embeddings must be detached")
    if bool((x["active_mask"] & ~x["object_valid"]).any()):
        raise ValueError("An active condition cannot refer to an invalid object")
    return b, k, o


class ObjectActionCritic(nn.Module):
    """Small learned visual model or the same interaction stack on frozen features."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        c, d = config, config.model_dim
        if c.observation_mode == "pixels":
            self.visual = nn.Sequential(
                nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(512, d))
        else:
            self.visual = nn.Linear(c.embedding_dim, d)
        self.object_views = nn.Linear(c.num_views * d, d)
        self.object_history = nn.Linear(c.history_steps * d, d)
        self.object_features = (nn.Linear(c.history_steps * c.object_feature_dim, d)
                                if c.object_feature_dim else None)
        self.roles = nn.Linear(c.role_dim, d)
        self.active = nn.Linear(1, d, bias=False)
        self.proprio = nn.Linear(8, d)
        self.goal = nn.Linear(c.goal_dim, d)
        self.language = nn.Linear(c.language_embedding_dim, d) if c.language_embedding_dim else None
        self.actions = nn.Linear(7, d)
        self.history_positions = nn.Parameter(torch.randn(c.history_steps, d) * .02)
        self.view_positions = nn.Parameter(torch.randn(c.num_views, d) * .02)
        self.action_positions = nn.Parameter(torch.randn(c.prefix_steps, d) * .02)
        self.token_types = nn.Parameter(torch.randn(5, d) * .02)
        self.progress_query = nn.Parameter(torch.randn(1, 1, d) * .02)
        # Construct layers independently: TransformerEncoder's cloning would
        # initialize every block with identical weights.
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d, c.heads, dim_feedforward=4*d, dropout=0., activation="gelu",
            batch_first=True, norm_first=True) for _ in range(c.layers)])
        self.norm = nn.LayerNorm(d)
        self.progress_head = nn.Linear(d, 1)
        self.risk_head = nn.Linear(d, 1)

    def _visual(self, tensor):
        if self.config.observation_mode == "pixels":
            shape = tensor.shape[:-3]
            return self.visual(tensor.reshape(-1, *tensor.shape[-3:])).reshape(*shape, -1)
        return self.visual(tensor)

    def forward(self, x):
        b, k, o = validate_batch(x, self.config)
        c, d = self.config, self.config.model_dim
        scene_key, object_key = (("scene_rgb", "object_rgb") if c.observation_mode == "pixels"
                                 else ("scene_embeddings", "object_embeddings"))
        scene = self._visual(x[scene_key])
        scene = scene + self.history_positions[None, :, None] + self.view_positions[None, None]
        scene = scene.reshape(b, -1, d) + self.token_types[0]
        objects = self._visual(x[object_key])
        objects = self.object_views(objects.reshape(b, c.history_steps, o, c.num_views*d))
        objects = self.object_history(objects.permute(0, 2, 1, 3).reshape(b, o, -1))
        if self.object_features is not None:
            objects = objects + self.object_features(x["object_features"].permute(0, 2, 1, 3).reshape(b, o, -1))
        objects = objects + self.roles(x["roles"]) + self.active(x["active_mask"].unsqueeze(-1).to(objects.dtype))
        objects = objects + self.token_types[1]
        proprio = self.proprio(x["proprio"]) + self.history_positions[None] + self.token_types[2]
        goal = self.goal(x["goal"])
        if self.language is not None:
            goal = goal + self.language(x["language_embeddings"])
        goal = goal[:, None] + self.token_types[3]
        common = torch.cat((self.progress_query.expand(b, -1, -1), scene, proprio, goal), dim=1)
        common = common[:, None].expand(-1, k, -1, -1).reshape(b*k, -1, d)
        actions = self.actions(x["actions"]) + self.action_positions[None, None] + self.token_types[4]
        objects = objects[:, None].expand(-1, k, -1, -1).reshape(b*k, o, d)
        tokens = torch.cat((common, actions.reshape(b*k, c.prefix_steps, d), objects), dim=1)
        padding = torch.zeros(b, k, tokens.shape[1], dtype=torch.bool, device=tokens.device)
        padding[:, :, -o:] = ~x["object_valid"][:, None]
        for block in self.blocks:
            tokens = block(tokens, src_key_padding_mask=padding.reshape(b*k, -1))
        tokens = self.norm(tokens)
        progress = self.progress_head(tokens[:, 0]).reshape(b, k)
        logits = self.risk_head(tokens[:, -o:]).reshape(b, k, o)
        logits = logits.masked_fill(~x["object_valid"][:, None], 0.)
        return {"progress": progress, "violation_logits": logits}


def loss_terms(prediction, progress, violation, active_mask, beta, progress_valid=None):
    """Root-mean masked MSE + beta times per-candidate SUM of active BCE.

    Returns root terms so the trainer can weight independent families equally.
    No positive-class reweighting or prevalence-dependent thresholds are hidden.
    """
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    p, z = prediction["progress"], prediction["violation_logits"]
    if progress.shape != p.shape or violation.shape != z.shape or active_mask.shape != (p.shape[0], z.shape[-1]):
        raise ValueError("Label/mask shapes do not match predictions")
    if active_mask.dtype != torch.bool or violation.dtype != torch.bool:
        raise ValueError("Risk labels and active mask must be boolean")
    valid = torch.ones_like(p, dtype=torch.bool) if progress_valid is None else progress_valid
    if valid.shape != p.shape or valid.dtype != torch.bool or not bool(torch.isfinite(progress).all()):
        raise ValueError("Invalid progress labels or mask")
    mse = ((p-progress).square()*valid).sum(1)/valid.sum(1).clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(z, violation.to(z.dtype), reduction="none")
           * active_mask[:, None]).sum(-1).mean(1)
    root = mse + beta*bce
    return {"loss": root.mean(), "root_loss": root, "root_mse": mse, "root_bce_sum": bce}


def candidate_scores(prediction, active_mask, risk_weight):
    if not math.isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and nonnegative")
    p, z = prediction["progress"], prediction["violation_logits"]
    if active_mask.dtype != torch.bool or active_mask.shape != (p.shape[0], z.shape[-1]):
        raise ValueError("Invalid active mask")
    mean_risk = (torch.sigmoid(z)*active_mask[:, None]).sum(-1)/active_mask.sum(-1)[:, None].clamp_min(1)
    return p-risk_weight*mean_risk
