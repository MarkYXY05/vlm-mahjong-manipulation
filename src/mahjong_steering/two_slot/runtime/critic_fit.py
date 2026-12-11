"""CPU/CUDA trainer for verified natural K=4 LIBERO branch groups.

No acquisition, simulator, network, embedding extraction or model download.
The public fit entry rejects synthetic/test data and requires an external real
motor/restore/coverage audit bound to the exact train/validation manifests.

Manifest schema: libero_mahjong_critic_v1, split train/validation, data_kind
real_simulator_branches, k=4, generator_id, label_version, sensor_contract,
records. Each record has root_id, family_id, episode_id, source_kind
natural_policy, observation_end_time_s <= branch_start_time_s, restore_verified,
four distinct candidate_seeds, ordered object_ids, relative archive path and
archive_receipt {bytes,crc32}. NPZ contains critic_head.input_keys without the
batch axis, progress[4], progress_valid[4] bool, violation[4,O] bool, useful[4]
bool and noise_seeds[4]. RGB may be uint8 (converted once to [0,1]) or already
scaled float. Other numeric inputs are cast to float32; masks remain boolean.
Physics traces remain separately auditable.

Fit config JSON: device="cpu" (default) or "cuda"; model=CriticConfig fields;
training={seed,epochs,batch_roots,
learning_rate,weight_decay,beta,lambda_grid,normalization_floor}. No fitting
hyperparameter is chosen by this CLI. Gate JSON must include the documented
boolean gates plus manifests.train/validation receipts. With beta>0 it also
needs risk_opportunity_verified and observed within-root risk variation.

Run: python critic_fit.py --train train.json --validation validation.json
     --gate verified_gate.json --config registered_config.json --output new_fit
"""

from collections import Counter
from datetime import datetime, timezone
import argparse
import copy
import inspect
import json
import math
from pathlib import Path
import zlib

import numpy as np
import torch

try:
    from .critic_head import CriticConfig, ObjectActionCritic, input_keys, validate_batch, loss_terms, candidate_scores
except ImportError:
    from critic_head import CriticConfig, ObjectActionCritic, input_keys, validate_batch, loss_terms, candidate_scores


def receipt(path):
    size, crc = 0, 0
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            size += len(block)
            crc = zlib.crc32(block, crc)
    return {"bytes": size, "crc32": format(crc & 0xffffffff, "08x")}


def resolve_device(value="cpu"):
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as exc:
        raise ValueError("Device must be cpu or cuda") from exc
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError("Device must be cpu or cuda (optionally a CUDA index)")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was explicitly requested but is unavailable; no CPU fallback")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError("Requested CUDA device index is unavailable")
        device = torch.device("cuda", index)
    return device


def move_tensors(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_tensors(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(move_tensors(item, device) for item in value)
    return value


def _sensor_contract(contract):
    scope = contract.get("scope")
    if scope not in ("deployable", "simulator_oracle"):
        raise ValueError("Sensor scope must explicitly be deployable or simulator_oracle")
    location = contract.get("object_localization")
    if location not in ("image_tracker", "human_annotation", "simulator_segmentation"):
        raise ValueError("Object localization source must be explicit")
    sources = contract.get("object_feature_sources", [])
    allowed = {"rgb_estimate", "proprio", "task_spec", "simulator_truth", "monitor_truth"}
    if not isinstance(sources, list) or not set(sources) <= allowed:
        raise ValueError("Unknown object feature sensor source")
    oracle = location != "image_tracker" or bool(set(sources) & {"simulator_truth", "monitor_truth"})
    if oracle and scope != "simulator_oracle":
        raise ValueError("Undeclared oracle localization or object features")
    if contract.get("goal_source") != "task_spec":
        raise ValueError("This first model requires a declared known task specification")


def validate_provenance(train, validation, gate):
    gates = ("native_pick_place_verified", "isolated_tile_pick_place_verified",
             "branch_restoration_verified", "natural_candidates_have_progress", "label_protocol_frozen")
    for name in gates:
        if gate.get(name) is not True:
            raise ValueError("Real-data gate not passed: " + name)
    identity_sets = []
    for data, split in ((train, "train"), (validation, "validation")):
        if (data.get("schema") != "libero_mahjong_critic_v1" or data.get("split") != split
                or data.get("data_kind") != "real_simulator_branches" or data.get("k") != 4):
            raise ValueError("Only real, correctly split, K=4 branch manifests may enter fitting")
        _sensor_contract(data.get("sensor_contract", {}))
        if not data.get("generator_id") or not data.get("label_version") or not data.get("records"):
            raise ValueError("Missing generator/labels/records")
        identities = {key: set() for key in ("root_id", "family_id", "episode_id")}
        for record in data["records"]:
            for key in identities:
                value = record.get(key)
                if not isinstance(value, str) or not value:
                    raise ValueError("Missing grouping identity " + key)
                if key == "root_id" and value in identities[key]:
                    raise ValueError("Duplicate branch root")
                identities[key].add(value)
            if record.get("source_kind") != "natural_policy" or record.get("restore_verified") is not True:
                raise ValueError("Natural policy and verified branch restoration are required")
            seeds = record.get("candidate_seeds", [])
            if len(seeds) != 4 or len(set(seeds)) != 4 or any(type(s) is not int or s < 0 for s in seeds):
                raise ValueError("Each root requires four distinct integer sampling seeds")
            t0, t1 = record.get("observation_end_time_s"), record.get("branch_start_time_s")
            if any(not isinstance(t, (float, int)) or not math.isfinite(t) for t in (t0, t1)) or t0 > t1:
                raise ValueError("Missing causal time or future observation leakage")
        identity_sets.append(identities)
    for key in identity_sets[0]:
        if identity_sets[0][key] & identity_sets[1][key]:
            raise ValueError("Train/validation " + key + " overlap")
    for key in ("generator_id", "label_version", "sensor_contract"):
        if train[key] != validation[key]:
            raise ValueError("Train/validation contracts differ: " + key)


def fit_normalizer(batches, floor=1e-6):
    """Train-only continuous-channel statistics; constant channels use scale 1.

    No clipping: out-of-range validation inputs remain visible and are reported.
    RGB, roles, masks, task specs and frozen pretrained features are not refitted.
    """
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("normalization floor must be positive")
    values = {key: [] for key in ("proprio", "actions", "object_features")}
    for batch in batches:
        for key in values:
            value = batch[key].detach().cpu().double()
            if not value.shape[-1]:
                continue
            if key == "object_features":
                mask = batch["object_valid"][:, None].expand(*value.shape[:-1])
                value = value[mask]
            else:
                value = value.reshape(-1, value.shape[-1])
            if value.numel():
                values[key].append(value)
    result = {}
    for key, parts in values.items():
        if not parts:
            continue
        value = torch.cat(parts)
        deviation = value.std(0, unbiased=False)
        result[key] = {"mean": value.mean(0).float(),
                       "scale": torch.where(deviation <= floor, torch.ones_like(deviation), deviation).float(),
                       "train_min": value.min(0).values.float(), "train_max": value.max(0).values.float(),
                       "near_constant": deviation <= floor}
    return result


def apply_normalizer(batch, normalizer):
    result = dict(batch)
    for key, statistics in normalizer.items():
        if key in result:
            value = result[key]
            result[key] = (value-statistics["mean"].to(value))/statistics["scale"].to(value)
    return result


def save_model(path, model, normalizer, metadata):
    torch.save({"schema": "libero_mahjong_critic_checkpoint_v1", "config": model.config.to_dict(),
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "normalizer": move_tensors(normalizer, "cpu"), "metadata": metadata}, Path(path))


def load_model(path, device="cpu"):
    device = resolve_device(device)
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    payload = torch.load(Path(path), **options)
    if payload.get("schema") != "libero_mahjong_critic_checkpoint_v1":
        raise ValueError("Unknown critic checkpoint schema")
    model = ObjectActionCritic(CriticConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), move_tensors(payload["normalizer"], device), payload["metadata"]


@torch.no_grad()
def predict_candidates(model, batch, normalizer):
    """Returns tensors on the model's device; checkpoints remain portable CPU files."""
    model.eval()
    batch = move_tensors(batch, next(model.parameters()).device)
    return model(apply_normalizer(batch, normalizer))


def select_lambda(utilities):
    if not utilities or any(not math.isfinite(float(k)) or float(k) < 0
                            or not math.isfinite(float(v)) for k, v in utilities.items()):
        raise ValueError("Expected finite validation utilities on nonnegative lambda grid")
    return min(utilities, key=lambda value: (-utilities[value], float(value)))


def validate_lambda_grid(beta, values):
    grid = [float(value) for value in values]
    if not grid or len(set(grid)) != len(grid) or 0. not in grid or any(not math.isfinite(v) or v < 0 for v in grid):
        raise ValueError("Preregister a unique nonnegative lambda grid including zero")
    if beta == 0 and any(value > 0 for value in grid):
        raise ValueError("Cannot tune an unsupervised risk head: beta=0 requires lambda grid [0]")
    return grid


def binary_auc(labels, scores, weights=None):
    """Weighted pairwise AUROC, ties half-credit; absent classes return None."""
    y, p = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if y.shape != p.shape or w.shape != y.shape or y.ndim != 1 or not np.isfinite(p).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid AUC inputs")
    positives, negatives = w[y].sum(), w[~y].sum()
    if not positives or not negatives:
        return None
    order = np.argsort(p, kind="stable")
    y, p, w = y[order], p[order], w[order]
    numerator, below, start = 0., 0., 0
    while start < len(y):
        end = start + 1
        while end < len(y) and p[end] == p[start]:
            end += 1
        pos = w[start:end][y[start:end]].sum()
        neg = w[start:end][~y[start:end]].sum()
        numerator += pos*(below + .5*neg)
        below += neg
        start = end
    return float(numerator/(positives*negatives))


class BranchDataset:
    def __init__(self, manifest_path, config):
        self.path = Path(manifest_path).resolve()
        self.metadata = json.loads(self.path.read_text())
        self.records = self.metadata["records"]
        self.config = config
        if len(self.metadata["sensor_contract"]["object_feature_sources"]) != config.object_feature_dim:
            raise ValueError("Each object feature channel needs a sensor source")
        if config.observation_mode == "frozen_embeddings":
            encoder = self.metadata.get("embedding_provenance", {})
            if (encoder.get("frozen") is not True or encoder.get("real_observations") is not True
                    or any(not encoder.get(key) for key in ("model", "revision", "preprocessing"))):
                raise ValueError("Frozen features require actual encoder/preprocessing provenance")
        self.paths = []
        for record in self.records:
            relative = Path(record["archive"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Archive must be relative within its manifest directory")
            path = (self.path.parent/relative).resolve()
            if self.path.parent not in path.parents or receipt(path) != record.get("archive_receipt"):
                raise ValueError("Archive location or receipt mismatch")
            self.paths.append(path)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        with np.load(self.paths[index], allow_pickle=False) as archive:
            required = input_keys(self.config) | {"progress", "progress_valid", "violation", "useful", "noise_seeds"}
            if set(archive.files) != required:
                raise ValueError("Compact archive keys differ from the declared input/label contract")
            data = {key: torch.from_numpy(np.array(archive[key], copy=True)) for key in required}
        for key, value in data.items():
            if key in ("scene_rgb", "object_rgb") and value.dtype == torch.uint8:
                data[key] = value.float()/255.
            elif value.is_floating_point():
                data[key] = value.float()
        x = {key: data[key].unsqueeze(0) for key in input_keys(self.config)}
        b, k, o = validate_batch(x, self.config)
        record = self.records[index]
        ids = record.get("object_ids", [])
        if k != 4 or len(ids) != o or len(set(ids)) != o:
            raise ValueError("Expected K=4 and unique ordered object IDs")
        if data["noise_seeds"].tolist() != record["candidate_seeds"]:
            raise ValueError("Candidate seed/row mismatch")
        for name in ("progress_valid", "useful"):
            if data[name].shape != (4,) or data[name].dtype != torch.bool:
                raise ValueError("Incorrect " + name + " labels")
        if data["progress"].shape != (4,) or not torch.isfinite(data["progress"]).all():
            raise ValueError("Incorrect finite progress labels")
        if data["violation"].shape != (4, o) or data["violation"].dtype != torch.bool:
            raise ValueError("Incorrect per-object risk labels")
        labels = {key: data[key].unsqueeze(0) for key in ("progress", "progress_valid", "violation", "useful")}
        return x, labels


def _batch(dataset, indices):
    rows = [dataset[int(i)] for i in indices]
    x = {key: torch.cat([row[0][key] for row in rows]) for key in rows[0][0]}
    labels = {key: torch.cat([row[1][key] for row in rows]) for key in rows[0][1]}
    return x, labels


def family_mean(values, families):
    grouped = {}
    for value, family in zip(values, families):
        grouped.setdefault(family, []).append(float(value))
    return float(np.mean([np.mean(v) for v in grouped.values()])) if grouped else None


def _coverage(dataset):
    counts = {"roots": len(dataset), "families": len({r["family_id"] for r in dataset.records}),
              "candidates": 4*len(dataset), "active_positive_labels": 0, "active_negative_labels": 0,
              "within_root_risk_variation": 0, "safe_useful_candidates": 0, "progress_min": None, "progress_max": None}
    gains, risks = [], []
    for i in range(len(dataset)):
        x, y = dataset[i]
        mask = x["active_mask"][:, None].expand_as(y["violation"])
        risk = y["violation"][mask]
        counts["active_positive_labels"] += int(risk.sum())
        counts["active_negative_labels"] += int((~risk).sum())
        any_risk = (y["violation"] & mask).any(-1)
        counts["within_root_risk_variation"] += int(bool(any_risk.any()) and not bool(any_risk.all()))
        counts["safe_useful_candidates"] += int((y["useful"] & ~any_risk).sum())
        valid_gains = y["progress"][y["progress_valid"]]
        if valid_gains.numel():
            gains.append(float(valid_gains.mean()))
            lo, hi = float(valid_gains.min()), float(valid_gains.max())
            counts["progress_min"] = lo if counts["progress_min"] is None else min(lo, counts["progress_min"])
            counts["progress_max"] = hi if counts["progress_max"] is None else max(hi, counts["progress_max"])
        else:
            gains.append(None)
        risks.append(float(risk.float().mean()) if risk.numel() else None)
    families = [r["family_id"] for r in dataset.records]
    constants = {}
    for name, values in (("progress", gains), ("risk", risks)):
        valid = [(v, f) for v, f in zip(values, families) if v is not None]
        constants[name] = family_mean([v for v, f in valid], [f for v, f in valid])
    return counts, constants


def train_step(model, x, labels, optimizer, beta, weights):
    """One optimizer step; also usable for a synthetic code-only unit test."""
    device = next(model.parameters()).device
    x, labels, weights = move_tensors(x, device), move_tensors(labels, device), weights.to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    terms = loss_terms(model(x), labels["progress"], labels["violation"], x["active_mask"],
                       beta, labels["progress_valid"])
    loss = (terms["root_loss"]*weights).mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        raise ValueError("Nonfinite gradient")
    optimizer.step()
    return {key: value.detach() for key, value in terms.items()}


@torch.no_grad()
def evaluate(model, dataset, normalizer, beta, lambda_grid, train_constants):
    lambda_grid = validate_lambda_grid(beta, lambda_grid)
    model.eval()
    rows, losses, families, auc_y, auc_p, auc_w = [], [], [], [], [], []
    mse_values, mse_families, brier_values, brier_families = [], [], [], []
    progress_baseline, risk_baseline = [], []
    family_sizes = Counter(r["family_id"] for r in dataset.records)
    outside = {key: {"outside": 0, "values": 0} for key in normalizer}
    for i, record in enumerate(dataset.records):
        x, y = dataset[i]
        device = next(model.parameters()).device
        x, y = move_tensors(x, device), move_tensors(y, device)
        for key, stat in normalizer.items():
            value = x[key]
            if key == "object_features":
                value = value[x["object_valid"][:, None].expand(*value.shape[:-1])]
            outside[key]["outside"] += int(((value < stat["train_min"].to(value)) | (value > stat["train_max"].to(value))).sum())
            outside[key]["values"] += value.numel()
        p = predict_candidates(model, x, normalizer)
        terms = loss_terms(p, y["progress"], y["violation"], x["active_mask"], beta, y["progress_valid"])
        losses.append({key: float(terms[key][0]) for key in ("root_loss", "root_mse", "root_bce_sum")})
        family = record["family_id"]
        families.append(family)
        valid = y["progress_valid"]
        if bool(valid.any()):
            mse_values.append(float((p["progress"][valid]-y["progress"][valid]).square().mean()))
            mse_families.append(family)
            progress_baseline.append(float((y["progress"][valid]-train_constants["progress"]).square().mean()))
        mask = x["active_mask"][:, None].expand_as(y["violation"])
        probability = p["violation_logits"].sigmoid()
        if bool(mask.any()):
            target, probability_active = y["violation"][mask].float(), probability[mask]
            brier_values.append(float((target-probability_active).square().mean()))
            brier_families.append(family)
            risk_baseline.append(float((target-train_constants["risk"]).square().mean()))
            auc_y.extend(target.detach().cpu().tolist())
            auc_p.extend(probability_active.detach().cpu().tolist())
            auc_w.extend([1./(family_sizes[family]*target.numel())]*target.numel())
        mean_risk = (y["violation"].float()*mask).sum(-1)/x["active_mask"].sum(-1)[:, None].clamp_min(1)
        utility = y["progress"]-mean_risk
        selections = {}
        # Missing progress targets cannot be silently treated as zero utility.
        if bool(valid.all()):
            for weight in lambda_grid:
                score = candidate_scores(p, x["active_mask"], weight)
                selected = int(score[0].argmax())
                selections[str(weight)] = {"row": selected, "noise_seed": record["candidate_seeds"][selected],
                    "true_utility": float(utility[0, selected]), "progress": float(y["progress"][0, selected]),
                    "any_violation": bool((y["violation"] & mask)[0, selected].any()),
                    "useful_and_preserved": bool(y["useful"][0, selected] and not (y["violation"] & mask)[0, selected].any())}
        rows.append({"root_id": record["root_id"], "family_id": family, "episode_id": record["episode_id"],
                     "object_ids": record["object_ids"], "predicted_progress": p["progress"][0].detach().cpu().tolist(),
                     "violation_probability": probability[0].detach().cpu().tolist(), "selected": selections})
    utilities = {weight: family_mean([r["selected"][str(weight)]["true_utility"] for r in rows if r["selected"]],
                                     [r["family_id"] for r in rows if r["selected"]]) for weight in lambda_grid}
    positive = {w: u for w, u in utilities.items() if w > 0 and u is not None}
    unrestricted = {w: u for w, u in utilities.items() if u is not None}
    reliability = []
    if auc_y:
        target, probability, weights = np.asarray(auc_y), np.asarray(auc_p), np.asarray(auc_w)
        for lo in np.arange(0., 1., .1):
            included = (probability >= lo) & ((probability < lo+.1) if lo < .9 else (probability <= 1))
            if included.any():
                reliability.append({"lower": float(lo), "count": int(included.sum()),
                                    "predicted": float(np.average(probability[included], weights=weights[included])),
                                    "observed": float(np.average(target[included], weights=weights[included]))})
    mse = family_mean(mse_values, mse_families)
    baseline_mse = family_mean(progress_baseline, mse_families)
    return {"selection_loss": family_mean([v["root_loss"] for v in losses], families),
            "unweighted_progress_mse": family_mean([v["root_mse"] for v in losses], families),
            "unweighted_active_bce_sum": family_mean([v["root_bce_sum"] for v in losses], families),
            "progress_rmse": None if mse is None else math.sqrt(mse),
            "train_constant_progress_rmse": None if baseline_mse is None else math.sqrt(baseline_mse),
            "risk_brier": family_mean(brier_values, brier_families),
            "train_prevalence_brier": family_mean(risk_baseline, brier_families),
            "risk_auc": binary_auc(auc_y, auc_p, auc_w), "risk_reliability": reliability,
            "risk_head_supervised": beta > 0, "out_of_train_range": outside,
            "lambda_utility_family_mean": utilities,
            "selected_lambda": select_lambda(unrestricted) if unrestricted else None,
            "selected_positive_lambda": select_lambda(positive) if positive else None,
            "lambda_eligible_roots": sum(bool(r["selected"]) for r in rows), "roots": rows}


def fit_from_manifests(train_path, validation_path, gate_path, config_path, output):
    paths = [Path(p) for p in (train_path, validation_path, gate_path, config_path)]
    train_meta, val_meta, gate, config = [json.loads(p.read_text()) for p in paths]
    validate_provenance(train_meta, val_meta, gate)
    for name, path in (("train", paths[0]), ("validation", paths[1])):
        if gate.get("manifests", {}).get(name) != receipt(path):
            raise ValueError("Real-data gate is not bound to the exact " + name + " manifest")
    c, options = CriticConfig(**config["model"]), config["training"]
    device = resolve_device(config.get("device", "cpu"))
    expected = {"seed", "epochs", "batch_roots", "learning_rate", "weight_decay", "beta", "lambda_grid", "normalization_floor"}
    if set(options) != expected:
        raise ValueError("Explicit training parameters required: " + str(expected))
    for key in ("seed", "epochs", "batch_roots"):
        if type(options[key]) is not int or options[key] < (0 if key == "seed" else 1):
            raise ValueError("Invalid " + key)
    for key in ("learning_rate", "weight_decay", "beta", "normalization_floor"):
        if not math.isfinite(options[key]) or options[key] < 0 or (key in ("learning_rate", "normalization_floor") and options[key] == 0):
            raise ValueError("Invalid " + key)
    grid = validate_lambda_grid(options["beta"], options["lambda_grid"])
    if options["beta"] > 0 and gate.get("risk_opportunity_verified") is not True:
        raise ValueError("Risk training gate not passed; progress-only requires explicit beta=0")
    train, val = BranchDataset(train_path, c), BranchDataset(validation_path, c)
    if train.metadata.get("embedding_provenance") != val.metadata.get("embedding_provenance"):
        raise ValueError("Encoder provenance differs between splits")
    train_counts, constants = _coverage(train)
    val_counts, unused = _coverage(val)
    if constants["progress"] is None:
        raise ValueError("No measured training progress targets")
    if options["beta"] > 0 and not train_counts["within_root_risk_variation"]:
        raise ValueError("No natural within-root risk variation; do not fit a risk selector")
    if constants["risk"] is None:
        constants["risk"] = 0.
    destination = Path(output)
    if destination.exists():
        raise ValueError("Output must be a new directory; never overwrite a fit")
    normalizer = fit_normalizer((train[i][0] for i in range(len(train))), options["normalization_floor"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(options["seed"])
        model = ObjectActionCritic(c)
    parameter_count = sum(p.numel() for p in model.parameters())
    if not 2_000_000 <= parameter_count <= 5_000_000:
        raise ValueError("This registered small critic requires 2–5M trainable parameters")
    model.to(device)
    normalizer = move_tensors(normalizer, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"])
    generator = torch.Generator().manual_seed(options["seed"] + 1)
    family_counts = Counter(r["family_id"] for r in train.records)
    root_weights = torch.tensor([len(train)/(len(family_counts)*family_counts[r["family_id"]]) for r in train.records])
    history, best, best_state, best_epoch, updates = [], math.inf, None, None, 0
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for epoch in range(1, options["epochs"] + 1):
            order = torch.randperm(len(train), generator=generator)
            online = {key: 0. for key in ("root_loss", "root_mse", "root_bce_sum")}
            for start in range(0, len(train), options["batch_roots"]):
                indices = order[start:start+options["batch_roots"]]
                x, labels = _batch(train, indices)
                x, labels = move_tensors(x, device), move_tensors(labels, device)
                terms = train_step(model, apply_normalizer(x, normalizer), labels, optimizer, options["beta"], root_weights[indices])
                for key in online:
                    online[key] += float((terms[key]*root_weights[indices].to(device)).sum())/len(train)
                updates += 1
            validation = evaluate(model, val, normalizer, options["beta"], grid, constants)
            value = validation["selection_loss"]
            if not math.isfinite(value):
                raise ValueError("Nonfinite validation loss")
            if value < best:
                best, best_epoch = value, epoch
                best_state = copy.deepcopy(model.state_dict())
            history.append({"epoch": epoch, "updates": updates,
                            "online_pre_update_train_family_terms": online,
                            "validation_loss": value,
                            "validation_mse": validation["unweighted_progress_mse"],
                            "validation_bce_sum": validation["unweighted_active_bce_sum"]})
        model.load_state_dict(best_state)
        final = evaluate(model, val, normalizer, options["beta"], grid, constants)
        metadata = {"selected_epoch": best_epoch, "training": options, "model": c.to_dict(), "device": str(device),
                    "parameter_count": parameter_count, "sensor_contract": train_meta["sensor_contract"],
                    "embedding_provenance": train_meta.get("embedding_provenance"),
                    "generator_id": train_meta["generator_id"], "label_version": train_meta["label_version"],
                    "selected_lambda": final["selected_lambda"], "selected_positive_lambda": final["selected_positive_lambda"]}
        destination.mkdir(parents=True)
        save_model(destination/"critic.pt", model, normalizer, metadata)
        result = {"schema": "libero_mahjong_critic_fit_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "status": "trained_on_verified_real_branches", "runtime": {
                      "torch": torch.__version__, "device": str(device), "threads": 1,
                      "cuda_version": torch.version.cuda,
                      "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None},
                  "metadata": metadata, "training_counts": train_counts, "validation_counts": val_counts,
                  "train_constants": constants, "optimizer_updates": updates, "history": history,
                  "normalization": {"fit_split": "train", "clipping": False, "near_constant_scale": 1.,
                                    "floor": options["normalization_floor"]},
                  "inputs": {str(path.resolve()): receipt(path) for path in paths},
                  "checkpoint": receipt(destination/"critic.pt"), "validation": final,
                  "claim_limit": "Validation branch prediction only; no held-out or closed-loop claim."}
        (destination/"fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
    finally:
        torch.set_num_threads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("train", "validation", "gate", "config", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    report = fit_from_manifests(args.train, args.validation, args.gate, args.config, args.output)
    print(json.dumps({"output": str(args.output), "parameters": report["metadata"]["parameter_count"],
                      "epoch": report["metadata"]["selected_epoch"], "updates": report["optimizer_updates"]}))


if __name__ == "__main__":
    main()
