"""CPU pilot fits on layout-separated state/action data; keep blind seeds sealed."""

import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from .models import Motor, Critic

FOLDER = Path(__file__).resolve().parents[3] / "training_data/historical/ttg-v2/training_data"


def dump(path, data):
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def data(kind, split, folder=FOLDER, board_limit=None):
    keys = ["objects", "mask", "context", "actions"]
    if kind == "critic":
        keys += ["progress", "active", "risk"]
    with np.load(folder / f"{kind}_{split}.npz", allow_pickle=False) as z:
        if board_limit is None:
            return [torch.from_numpy(z[k]) for k in keys]
        board = z["seed"]
        chosen = np.random.default_rng(12711).permutation(np.unique(board))[
            :board_limit
        ]
        indices = np.flatnonzero(np.isin(board, chosen))
        return [torch.from_numpy(z[k][indices]) for k in keys]


def run(kind, steps, batch, seed, dataset, destination, board_limit=None):
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / f"{kind}_fit.json"
    if report_path.exists():
        saved_fit = json.loads(report_path.read_text())
        if (
            (saved_fit["steps"], saved_fit["batch"], saved_fit["seed"])
            == (
                steps,
                batch,
                seed,
            )
            and saved_fit.get("board_limit") == board_limit
            and (destination / f"{kind}_pilot.pt").exists()
        ):
            print(f"Existing completed fit: {report_path}")
            return
        raise FileExistsError(
            f"Use a separate data directory for a new fit. Existing report: {report_path}"
        )
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    train = data(kind, "train", dataset, board_limit)
    val = data(kind, "validation", dataset)
    od, gd = train[0].shape[-1], train[2].shape[-1]
    net = (Motor if kind == "motor" else Critic)(od, gd)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.00065 if kind == "motor" else 0.00075,
        weight_decay=0.0001,
    )
    best = float("inf")
    records = []
    start = time.monotonic()
    if kind == "critic":
        positives = float(train[6][train[5]].sum())
        pw = float(np.sqrt((int(train[5].sum()) - positives) / max(positives, 1)))
        pos_weight = torch.tensor(min(pw, 12.0))

    def loss(v, gen):
        if kind == "motor":
            return net.loss(*v, gen)
        o, m, g, a, delta, active, risk = v
        pr, log = net(o, m, g, a)
        return F.mse_loss(pr, delta) + F.binary_cross_entropy_with_logits(
            log[active], risk[active], pos_weight=pos_weight
        )

    for k in range(1, steps + 1):
        if k > steps * 0.72:
            for group in opt.param_groups:
                group["lr"] = (0.00065 if kind == "motor" else 0.00075) * 0.35
        ids = torch.randint(len(train[0]), (batch,), generator=gen)
        opt.zero_grad()
        l = loss([v[ids] for v in train], gen)
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if k not in (1, steps) and k % 100:
            continue
        ev = torch.Generator().manual_seed(22193)
        chosen = torch.randperm(len(val[0]), generator=ev)[: min(512, len(val[0]))]
        with torch.no_grad():
            total = sum(
                float(loss([v[i] for v in val], ev)) * len(i) for i in chosen.split(48)
            ) / len(chosen)
        records.append(
            dict(
                step=k,
                validation_loss=total,
                elapsed_s=round(time.monotonic() - start, 2),
            )
        )
        if total < best:
            best = total
            at = k
            saved = copy.deepcopy(net.state_dict())
            torch.save(
                dict(
                    model_type=kind,
                    state_dict=saved,
                    object_dim=od,
                    context_dim=gd,
                    horizon=36,
                    action_dim=5,
                    seed=seed,
                    step=k,
                ),
                destination / f"{kind}_pilot.pt",
            )
        if k == 1 or k % 400 == 0 or k == steps:
            print(kind, k, total, flush=True)
    report = dict(
        model=kind,
        board_limit=board_limit,
        seed=seed,
        steps=steps,
        batch=batch,
        parameters=sum(p.numel() for p in net.parameters()),
        selected_step=at,
        validation_loss=best,
        train_rows=len(train[0]),
        validation_rows=len(val[0]),
        validation_history=records,
        teacher_context=True,
        device="cpu",
    )
    if kind == "critic":
        net.load_state_dict(saved)
        with torch.no_grad():
            pp, ll = net(*val[:4])
        active = val[5].numpy()
        y = val[6].numpy()[active]
        report.update(
            validation_progress_MAE=float((pp - val[4]).abs().mean()),
            train_mean_progress_validation_MAE=float(
                (val[4] - train[4].mean()).abs().mean()
            ),
            object_risk_prevalence=float(y.mean()),
            object_risk_average_precision=average_precision_score(
                y, ll.numpy()[active]
            ),
            train_positive_weight=float(pos_weight),
        )
    dump(report_path, report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["motor", "critic"])
    ap.add_argument("--dataset", type=Path, default=FOLDER)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--board-limit", type=int, help="Replay a historical training-board subset")
    args = ap.parse_args()
    # Frozen paired study recipes, including the full run before checkpoint selection.
    steps, batch, seed = (2100, 48, 7187) if args.kind == "motor" else (1400, 64, 7193)
    run(args.kind, args.steps if args.steps is not None else steps,
        args.batch if args.batch is not None else batch,
        args.seed if args.seed is not None else seed, args.dataset, args.output, args.board_limit)
