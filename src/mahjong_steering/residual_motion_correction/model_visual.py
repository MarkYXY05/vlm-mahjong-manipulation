"""Conditional C's frozen wrist encoder, shared by caching and deployment.

No download occurs by default. A genuine current/latest-available RGB wrist frame
is required; its original timestamp is retained when the same frame is reused.
"""
import numpy as np
import torch


class FrozenWristEncoder:
    def __init__(self, source="facebook/dinov2-small", device="cpu", allow_download=False):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(source, local_files_only=not allow_download)
        self.encoder = AutoModel.from_pretrained(source, local_files_only=not allow_download)
        self.encoder.to(device).eval().requires_grad_(False)
        if self.encoder.config.hidden_size != 384 or self.encoder.config.patch_size != 14:
            raise ValueError("Approved visual encoder is DINOv2 ViT-S/14")
        self.device = torch.device(device)
        self.metadata = {"encoder": "facebook/dinov2-small", "loaded_from": str(source),
                         "upstream_revision": getattr(self.encoder.config, "_commit_hash", None),
                         "frozen": True, "pooling": "2x2 patch means ordered TL,TR,BL,BR; no CLS",
                         "parameters": sum(p.numel() for p in self.encoder.parameters()),
                         "preprocessor": self.processor.to_dict()}
        self.latest = None

    @torch.no_grad()
    def encode(self, rgb):
        value = np.asarray(rgb)
        if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
            raise ValueError("Expected a real uint8 HxWx3 RGB wrist image")
        inputs = self.processor(images=value, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        tokens = self.encoder(**inputs).last_hidden_state[:, 1:]
        side = int(np.sqrt(tokens.shape[1]))
        if side*side != tokens.shape[1] or side % 2:
            raise ValueError("Need an even square patch grid for 2x2 spatial pooling")
        grid, half = tokens.reshape(1, side, side, 384), side//2
        pooled = torch.cat([grid[:, y:y+half, x:x+half].mean((1, 2))
                            for y in (0, half) for x in (0, half)], dim=-1)[0]
        return pooled.cpu().numpy()

    def observe(self, rgb, frame_time_s):
        time = float(frame_time_s)
        if not np.isfinite(time) or (self.latest is not None and time < self.latest[0]):
            raise ValueError("Wrist frame times must be monotonic")
        self.latest = (time, self.encode(rgb))

    def features_at(self, action_time_s):
        now = float(action_time_s)
        if self.latest is None or not np.isfinite(now) or self.latest[0] > now:
            raise ValueError("No real nonfuture wrist observation is available")
        return self.latest[1].copy(), {"frame_time_s": self.latest[0], "frame_age_s": now-self.latest[0]}
