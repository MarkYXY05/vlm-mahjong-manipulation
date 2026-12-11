"""Train B/C from registered, real pre-action grasp tuples on a local CPU.

Formal gradients never use development/confirmation/test episodes. Outcomes only
select successful, actually executed TRAIN intervention prefixes for refinement;
they are never model features. Validation can select an epoch, not feed gradients.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from residual_motion_correction import (ResidualNet, ResidualPolicy, make_input, controller_arrays,
                            save_checkpoint, FEATURE_NAMES, CONVENTIONS)

RECIPE = {"seed": 291129, "epochs": 250, "learning_rate": .001, "weight_decay": .0001,
          "smooth_l1_beta_native": .1, "gradient_clip_norm": 1., "threads": 1,
          "selection": "earliest minimum family-weighted validation SmoothL1, or fixed final epoch when no validation exists",
          "feature_scale_floor": [.001, .001, .001, .01, .01, .02, .02, .1]}
WIDTH_NAMES = {-1: "fixed_bias", 0: "linear8", 64: "mlp64", 128: "mlp128", 512: "mlp512"}


def read(path):
    return json.loads(Path(path).read_text())


def receipt(path):
    blob = Path(path).read_bytes()
    return {"bytes": len(blob), "crc32": "%08x" % (zlib.crc32(blob) & 0xffffffff)}


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n"); temp.replace(path)


def family_weights(rows):
    """Equal families, then equal episodes, then equal retained steps per episode."""
    episodes = defaultdict(set)
    counts = Counter((r["family_id"], r["episode_id"]) for r in rows)
    for family, episode in counts:
        episodes[family].add(episode)
    return np.array([1./(len(episodes)*len(episodes[r["family_id"]])*counts[r["family_id"], r["episode_id"]])
                     for r in rows], np.float64)


def successful(outcome):
    if not isinstance(outcome.get("direct_upright_lift"), bool) or not isinstance(outcome.get("protected_fallen"), list):
        raise ValueError("Intervention outcomes require explicit direct_upright_lift bool and protected_fallen list")
    return outcome["direct_upright_lift"] and not outcome["protected_fallen"]


def load_dataset(paths, mode):
    entries, ignored, receipts = [], [], {}
    family_splits = defaultdict(set)
    for path in paths:
        path = Path(path)
        manifest = read(path)
        if manifest.get("schema") != "grasp_residual_motion_correction_dataset_v1":
            raise ValueError("Wrong residual dataset schema: " + str(path))
        receipts[str(path)] = receipt(path)
        for entry in manifest["episodes"]:
            e = dict(entry, base=str(path.parent))
            if e["split"] not in ("train", "validation", "development", "confirmation", "test"):
                raise ValueError("Unknown source split")
            family_splits[e["family_id"]].add(e["split"])
            if e["split"] not in ("train", "validation"):
                ignored.append({"episode_id": e["episode_id"], "reason": "excluded_split_"+e["split"]}); continue
            if e["source_kind"] not in ("geometric_imitation", "residual_intervention"):
                raise ValueError("Unknown residual data source kind")
            if e.get("outcome"):
                e["outcome_data"] = read(path.parent/e["outcome"])
                receipts[str(path.parent/e["outcome"])] = receipt(path.parent/e["outcome"])
            entries.append(e)
    if any(len(v) > 1 for v in family_splits.values()):
        raise ValueError("A registered family occurs in more than one split")
    # A positive intervention is not useful causal contrast unless a sibling actually failed.
    groups = defaultdict(list)
    for e in entries:
        if e["source_kind"] == "residual_intervention":
            if not e.get("root_id"):
                raise ValueError("Intervention needs original same-state root_id")
            if "outcome_data" in e:
                groups[(e["family_id"], e["root_id"])].append(successful(e["outcome_data"]))
    contrasting = {key for key, values in groups.items() if any(values) and not all(values)}
    rows, seen = [], set()
    for e in entries:
        kind = e["source_kind"]
        reason = None
        if kind == "residual_intervention":
            if mode == "imitation": reason = "intervention_not_in_imitation_fit"
            elif e["split"] != "train": reason = "intervention_refinement_train_only"
            elif "outcome_data" not in e: reason = "intervention_outcome_not_finished"
            elif (e["family_id"], e["root_id"]) not in contrasting: reason = "no_measured_same_root_outcome_contrast"
            elif not successful(e["outcome_data"]): reason = "failed_intervention_retained_in_denominator_only"
        if reason:
            ignored.append({"episode_id": e["episode_id"], "reason": reason}); continue
        source = Path(e["base"])/e["tuples"]
        receipts[str(source)] = receipt(source)
        text = source.read_text()
        logs = json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
        previous_pad = previous_time = None
        for ordinal, row in enumerate(logs):
            if not row.get("policy_command", False):
                continue  # Scripted preposition cannot provide a residual label.
            pad, now = row["pad_world_m"], float(row["time_s"])
            prev_pad = row.get("previous_pad_world_m", previous_pad)
            prev_time = row.get("previous_time_s", previous_time)
            previous_pad, previous_time = pad, now
            if not row.get("corridor_active", False):
                continue
            if kind == "residual_intervention" and not row.get("intervention_prefix", False):
                continue
            for name in ("family_id", "episode_id", "split"):
                if name in row and row[name] != e[name]:
                    raise ValueError("Tuple/manifest lineage mismatch: " + name)
            proposed, applied = np.asarray(row["proposed"], float), np.asarray(row["applied"], float)
            if proposed.shape != (7,) or applied.shape != (7,) or not np.isfinite(np.r_[proposed, applied]).all():
                raise ValueError("Nonfinite or incomplete paired commands")
            if not np.array_equal(proposed[2:], applied[2:]):
                raise ValueError("Residual training tuple changed a non-XY motor channel")
            ctrl = row.get("controller", e.get("controller"))
            if ctrl is None:
                raise ValueError("Actual controller scales must be logged")
            ilo, ihi, olo, ohi = controller_arrays(ctrl)
            x = make_input(pad, row["target_top_world_m"], proposed, now, prev_pad, prev_time)
            uid = row.get("sample_id", e["episode_id"]+"/"+str(row.get("control_tick", ordinal)))
            if uid in seen:
                raise ValueError("Repeated sample ID; do not duplicate a source trajectory")
            seen.add(uid)
            image = row.get("wrist_frame_path")
            image_time = row.get("wrist_frame_time_s")
            if image is not None and (image_time is None or not np.isfinite(image_time) or image_time > now+1e-9):
                raise ValueError("Wrist frame needs a nonfuture real timestamp")
            rows.append(dict(sample_id=uid, family_id=e["family_id"], episode_id=e["episode_id"], split=e["split"],
                             source_kind=kind, root_id=e.get("root_id"), x=x, y=(applied[:2]-proposed[:2]).astype(np.float32),
                             controller_scale=(ohi-olo)/(ihi-ilo), time_s=now,
                             wrist_frame_path=str(source.parent/image) if image else None,
                             wrist_frame_age_s=now-image_time if image else None))
    data = {split: [r for r in rows if r["split"] == split] for split in ("train", "validation")}
    if not data["train"]:
        raise ValueError("No real registered TRAIN motor/corridor tuples are available")
    if mode == "outcome" and not any(r["source_kind"] == "residual_intervention" for r in data["train"]):
        raise ValueError("Outcome refinement needs actual successful prefixes from contrasting TRAIN roots")
    if not any(r["source_kind"] == "geometric_imitation" for r in data["train"]):
        raise ValueError("Retain the original imitation pool in every fit")
    inventory = {"retained": {s: {"steps": len(v), "families": len({r["family_id"] for r in v}),
                                 "episodes": len({r["episode_id"] for r in v}),
                                 "by_source": dict(Counter(r["source_kind"] for r in v))} for s, v in data.items()},
                 "ignored_episodes": ignored, "intervention_roots": len(groups),
                 "contrasting_intervention_roots": len(contrasting), "input_receipts": receipts,
                 "development_or_test_gradient_rows": 0}
    return data, inventory


def training_weights(rows, mode):
    if mode == "imitation":
        return family_weights(rows)
    result = np.zeros(len(rows))
    families = sorted({r["family_id"] for r in rows})
    for family in families:
        kinds = {r["source_kind"] for r in rows if r["family_id"] == family}
        for kind in kinds:
            indices = [i for i, r in enumerate(rows) if r["family_id"] == family and r["source_kind"] == kind]
            result[indices] = family_weights([rows[i] for i in indices])/(len(families)*len(kinds))
    return result


def evaluate(prediction, rows):
    if not rows:
        return None
    target = np.asarray([r["y"] for r in rows])
    scales = np.asarray([r["controller_scale"] for r in rows])
    w = family_weights(rows)
    error_m = (prediction-target)*scales
    loss = F.smooth_l1_loss(torch.as_tensor(prediction), torch.as_tensor(target),
                          beta=RECIPE["smooth_l1_beta_native"], reduction="none").mean(-1).numpy()
    return {"smooth_l1_native": float(w@loss), "xy_rmse_mm": float(np.sqrt(w@(error_m**2).sum(1))*1000),
            "xy_mean_error_mm": (w@error_m*1000).tolist(), "families": len({r["family_id"] for r in rows}),
            "episodes": len({r["episode_id"] for r in rows}), "steps": len(rows),
            "family_rmse_mm": {f: float(np.sqrt(np.mean((error_m[[r["family_id"] == f for r in rows]]**2).sum(1)))*1000)
                               for f in sorted({r["family_id"] for r in rows})}}


def visual_features(path, rows):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        if meta.get("schema") != "genuine_wrist_dinov2_spatial_v1" or meta.get("encoder") != "facebook/dinov2-small":
            raise ValueError("C requires actual frozen DINOv2-S/14 features from genuine logged wrist images")
        by_id = {uid: i for i, uid in enumerate(z["sample_ids"].tolist())}
        if any(r["sample_id"] not in by_id for r in rows):
            raise ValueError("Missing actual wrist feature; do not fill with synthetic/zero imagery")
        result = np.asarray([z["features"][by_id[r["sample_id"]]] for r in rows], np.float32)
    if result.shape != (len(rows), 1536) or not np.isfinite(result).all():
        raise ValueError("Invalid genuine visual feature cache")
    return result, meta


def fit(args):
    started = time.monotonic()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError("Keep existing models immutable; choose a new output directory")
    data, inventory = load_dataset(args.dataset, args.mode)
    tr, va = data["train"], data["validation"]
    if args.mode == "outcome" and args.init_dir is None:
        raise ValueError("Outcome refinement must start from the saved imitation models")
    visual = args.visual_cache is not None
    if visual and (args.init_dir is None or args.c_trigger is None):
        raise ValueError("C requires saved B initialization and an actual development-trigger receipt")
    trigger = read(args.c_trigger) if visual else None
    if visual and trigger.get("triggered") is not True:
        raise ValueError("C was not triggered")
    torch.set_num_threads(1)
    xtr, ytr = np.array([r["x"] for r in tr]), np.array([r["y"] for r in tr])
    w = training_weights(tr, args.mode)
    mean = (xtr*w[:, None]).sum(0).astype(np.float32)
    scale = np.maximum(np.sqrt(((xtr-mean)**2*w[:, None]).sum(0)), RECIPE["feature_scale_floor"]).astype(np.float32)
    cache_visual = {}
    visual_mean = visual_scale = visual_meta = None
    if visual:
        for split, rows in data.items():
            if rows:
                cache_visual[split], visual_meta = visual_features(args.visual_cache, rows)
        visual_mean = (cache_visual["train"]*w[:, None]).sum(0).astype(np.float32)
        visual_scale = np.maximum(np.sqrt(((cache_visual["train"]-visual_mean)**2*w[:, None]).sum(0)), 1e-4).astype(np.float32)
    out.mkdir(parents=True)
    write(out/"data_inventory.json", inventory)
    physical = ytr*np.array([r["controller_scale"] for r in tr])
    magnitudes = np.linalg.norm(physical, axis=1)
    magnitude_report = {"units": "m", "uncapped_teacher_residual_norm": {
        "p50": float(np.quantile(magnitudes, .5)), "p90": float(np.quantile(magnitudes, .9)),
        "p99": float(np.quantile(magnitudes, .99)), "max": float(magnitudes.max()),
        "exact_zero_steps": int((magnitudes == 0).sum())}}
    if args.report_cap_m is not None:
        magnitude_report.update(report_only_cap_m=args.report_cap_m,
                                teacher_steps_exceeding_cap=int((magnitudes > args.report_cap_m).sum()),
                                family_weighted_fraction_exceeding_cap=float(w@(magnitudes > args.report_cap_m)))
    np.savez_compressed(out/"training_cache.npz", inputs=xtr, targets_native=ytr, weights=w,
                        family_ids=np.array([r["family_id"] for r in tr]), sample_ids=np.array([r["sample_id"] for r in tr]),
                        controller_scale_m=np.array([r["controller_scale"] for r in tr]))
    report = {"schema": "grasp_residual_fit_nov29_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "mode": args.mode, "variant": "C" if visual else "B", "recipe": dict(RECIPE, epochs=args.epochs),
              "dataset": inventory, "magnitude": magnitude_report, "conventions": CONVENTIONS,
              "c_trigger": trigger, "visual_encoder": visual_meta, "models": {},
              "scope": "Supervised real-command fit, not evidence of closed-loop grasp improvement",
              "normalization": "training rows only; frozen initializer normalization for outcome/C refinement",
              "training_weights": "equal families; within each family equal available source pools, equal episodes per pool, equal retained steps per episode"}
    for width in args.widths:
        name = WIDTH_NAMES[width]
        if visual and width != 512:
            raise ValueError("The approved C capacity is 512x512")
        torch.manual_seed(RECIPE["seed"])
        model = ResidualNet(width, visual)
        init_receipt = None
        local_mean, local_scale = mean, scale
        if args.init_dir is not None:
            initial_path = Path(args.init_dir)/(name+".npz")
            initial = ResidualPolicy.load(initial_path)
            if visual:
                model.initialize_from_b(initial.model)
            else:
                model.load_state_dict(initial.model.state_dict(), strict=True)
            local_mean, local_scale = initial.mean.numpy(), initial.scale.numpy()
            init_receipt = receipt(initial_path)
        x = torch.from_numpy(((xtr-local_mean)/local_scale).astype(np.float32))
        y = torch.from_numpy(ytr)
        wt = torch.from_numpy(w.astype(np.float32))
        vv = torch.from_numpy((cache_visual["train"]-visual_mean)/visual_scale) if visual else None
        validation_x = torch.from_numpy(((np.array([r["x"] for r in va])-local_mean)/local_scale).astype(np.float32)) if va else None
        validation_v = torch.from_numpy((cache_visual["validation"]-visual_mean)/visual_scale) if visual and va else None
        optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["learning_rate"], weight_decay=RECIPE["weight_decay"])
        history, best, selected, best_state = [], float("inf"), None, None
        model_started = time.monotonic()
        for epoch in range(1, args.epochs+1):
            model.train(); optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(tr), 512):
                sl = slice(begin, begin+512)
                prediction = model(x[sl], vv[sl] if vv is not None else None)
                loss = (F.smooth_l1_loss(prediction, y[sl], beta=RECIPE["smooth_l1_beta_native"],
                                         reduction="none").mean(-1)*wt[sl]).sum()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["gradient_clip_norm"])
            optimizer.step(); model.eval()
            with torch.no_grad():
                train_prediction = model(x, vv).numpy()
                val_prediction = model(validation_x, validation_v).numpy() if va else None
            train_metrics = evaluate(train_prediction, tr)
            val_metrics = evaluate(val_prediction, va) if va else None
            history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
            objective = val_metrics["smooth_l1_native"] if va else -epoch
            if objective < best:
                best, selected = objective, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        metadata = {"variant": "C" if visual else "B", "mode": args.mode, "model_name": name,
                    "selected_epoch": selected, "selection_used_validation": bool(va), "recipe": dict(RECIPE, epochs=args.epochs),
                    "train_families": sorted({r["family_id"] for r in tr}),
                    "validation_families": sorted({r["family_id"] for r in va}),
                    "initializer": init_receipt, "visual_encoder": visual_meta,
                    "report_only_cap_m": args.report_cap_m, "deployment_cap": "explicit call argument; not hidden in weights"}
        checkpoint = out/(name+".npz")
        save_checkpoint(checkpoint, model, local_mean, local_scale, metadata, visual_mean, visual_scale)
        deployed = ResidualPolicy.load(checkpoint)
        predictions, metrics = {}, {}
        for split, rows in data.items():
            if not rows:
                continue
            raw = np.array([r["x"] for r in rows])
            predictions[split] = deployed.predict(raw, cache_visual.get(split))
            metrics[split] = evaluate(predictions[split], rows)
        with torch.no_grad():
            exact = model(x, vv).numpy()
        reload_error = float(np.max(np.abs(exact-predictions["train"])))
        item = {"parameters": sum(p.numel() for p in model.parameters()), "selected_epoch": selected,
                "selection_used_validation": bool(va), "metrics": metrics, "checkpoint": receipt(checkpoint),
                "inference_reload_max_abs": reload_error, "seconds": time.monotonic()-model_started, "history": history}
        report["models"][name] = {k: v for k, v in item.items() if k != "history"}
        write(out/(name+"_fit.json"), item)
        np.savez_compressed(out/(name+"_predictions.npz"),
                            **{s+"_delta_native": v for s, v in predictions.items()},
                            **{s+"_sample_ids": np.array([r["sample_id"] for r in data[s]]) for s in predictions})
        report["seconds"] = time.monotonic()-started
        write(out/"fit.json", report)
        print(json.dumps({"model": name, "parameters": item["parameters"], "selected_epoch": selected,
                          "metrics": metrics, "seconds": item["seconds"], "output": str(checkpoint)}), flush=True)
    return report


def cache_visual(args):
    """Optional C: official frozen encoder; requires real files and an explicit trigger."""
    if read(args.c_trigger).get("triggered") is not True:
        raise ValueError("C not triggered; no encoder download or extraction")
    from PIL import Image
    from model_visual import FrozenWristEncoder
    data, inventory = load_dataset(args.dataset, args.mode)
    rows = data["train"]+data["validation"]
    if any(r["wrist_frame_path"] is None for r in rows):
        raise ValueError("C needs a genuine latest-available wrist image for every included step")
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    # Local-only by default. A caller must explicitly authorize any first download.
    encoder = FrozenWristEncoder(args.encoder, allow_download=args.allow_download)
    torch.set_num_threads(1)
    pooled, cached, image_receipts = [], {}, {}
    for i, row in enumerate(rows):
        path = row["wrist_frame_path"]
        if path not in cached:
            with Image.open(path) as im:
                value = encoder.encode(np.asarray(im.convert("RGB")))
            cached[path] = value; image_receipts[path] = receipt(path)
        pooled.append(cached[path])
        if (i+1) % 50 == 0:
            print(json.dumps({"genuine_visual_rows": i+1, "unique_images": len(cached)}), flush=True)
    metadata = {"schema": "genuine_wrist_dinov2_spatial_v1", **encoder.metadata,
                "input_receipts": inventory["input_receipts"], "image_receipts": image_receipts,
                "frame_age_s_max": float(max(r["wrist_frame_age_s"] for r in rows)),
                "frame_age_s_mean": float(np.mean([r["wrist_frame_age_s"] for r in rows]))}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, sample_ids=np.array([r["sample_id"] for r in rows]), features=pooled,
                        metadata=np.array(json.dumps(metadata, allow_nan=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fitter = sub.add_parser("fit")
    fitter.add_argument("--dataset", nargs="+", required=True, type=Path)
    fitter.add_argument("--output", required=True, type=Path)
    fitter.add_argument("--mode", choices=("imitation", "outcome"), default="imitation")
    fitter.add_argument("--widths", nargs="+", type=int, choices=list(WIDTH_NAMES), default=[512, 64, 128, 0, -1])
    fitter.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    fitter.add_argument("--init-dir", type=Path)
    fitter.add_argument("--report-cap-m", type=float)
    fitter.add_argument("--visual-cache", type=Path)
    fitter.add_argument("--c-trigger", type=Path)
    visual = sub.add_parser("cache-visual")
    visual.add_argument("--dataset", nargs="+", required=True, type=Path)
    visual.add_argument("--mode", choices=("imitation", "outcome"), default="imitation")
    visual.add_argument("--c-trigger", required=True, type=Path)
    visual.add_argument("--encoder", default="facebook/dinov2-small")
    visual.add_argument("--allow-download", action="store_true")
    visual.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        if args.epochs <= 0:
            raise ValueError("Epoch budget must be positive")
        fit(args)
    else:
        cache_visual(args)


if __name__ == "__main__":
    main()
