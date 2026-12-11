"""Publish stage-specific reader manifests and frame-accurate whole-manipulation demonstrations."""
import json
from pathlib import Path

import numpy as np


def write_stage_views(root, families):
    destination = root / "demonstrations"
    destination.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        cohort = [family for family in families if family["split"] == split]
        for stage in ("open", "close"):
            for kind in ("natural", "controlled"):
                folder = root / "compact" / kind
                with (folder / (split + ".json")).open() as file:
                    manifest = json.load(file)
                manifest["records"] = [record for record in manifest["records"] if record["stage"] == stage]
                manifest["stage"] = stage
                (folder / f"{stage}_{split}.json").write_text(json.dumps(manifest, indent=2) + "\n")
            segments = []
            for family in cohort:
                name = family["family"]
                folder = root / "families" / name
                with (folder / "source.json").open() as file:
                    episode = json.load(file)
                check = episode["checks"].get(stage, {})
                if not check.get("qualified"):
                    continue
                with np.load(folder / "source.npz") as archive:
                    phases = archive["phases"]
                start = int(np.flatnonzero(phases == f"{stage}_approach_-1")[0])
                end = check["frame"]
                assert 0 <= start < end <= len(phases)
                if stage == "close":
                    assert episode["checks"]["insertion"]["success"] and start >= episode["checks"]["insertion"]["frame"]
                assert all(value.startswith(stage + "_") or value == "settle_closed_row" for value in phases[start:end])
                left = int(np.flatnonzero(phases == f"{stage}_slide_-1")[0])
                right = int(np.flatnonzero(phases == f"{stage}_slide_1")[0])
                assert start < left < right < end
                segments.append(dict(family=name, split=split, stage=stage, source="physical_reference",
                                     source_trace=f"families/{name}/source.npz", source_video=f"families/{name}/source.mp4",
                                     path_base="dataset_root", action_start_inclusive=start, action_end_exclusive=end,
                                     video_first_frame=start, video_last_frame_inclusive=end, fps=20,
                                     first_slide_start=left, second_slide_start=right, qualified=True))
            (destination / f"{stage}_{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in segments))
