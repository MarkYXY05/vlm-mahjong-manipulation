"""Matched outcomes at teacher states and states reached by two motor decisions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
import torch
from paired_dataset import ROOT, read
from paired_learning import WEIGHTS, index_rows, load_array
from learning_data import observation_series, decode_action
from branches import K, branch_layout, join
from episodes import Trace, evaluate, dump
from scene import GROUPS, Scene, SUBSTEPS
from models import Motor, Critic

MOTOR = None
CRITIC = None
HORIZON_EXEC = 12


def networks(with_critic=False):
    global MOTOR, CRITIC
    torch.set_num_threads(1)

    def restore(kind, cls):
        cp = torch.load(
            WEIGHTS / f"{kind}_pilot.pt", map_location="cpu", weights_only=True
        )
        net = cls(cp["object_dim"], cp["context_dim"])
        net.load_state_dict(cp["state_dict"])
        net.eval()
        return net

    MOTOR = restore("motor", Motor)
    if with_critic:
        CRITIC = restore("critic", Critic)


def proposals(layout, a, r, seed, n=6):
    ob, mask, ctx = observation_series(layout, a)
    expand = lambda v: torch.from_numpy(np.broadcast_to(v, (n,) + v.shape).copy())
    obs = tuple(expand(v) for v in (ob[r], mask, ctx[r]))
    gen = torch.Generator().manual_seed(seed)
    x = MOTOR.sample(*obs, K, gen)
    y = np.stack(
        [decode_action(s, a["ee_xyz"][r], a["command"][r, 3]) for s in x.numpy()]
    )
    return y, obs


def draws(layout, a, r):
    seed = layout["seed"] * 20000 + r * 9 + GROUPS.index(layout["target"])
    y, _ = proposals(layout, a, r, seed)
    return {f"motor_{i}": chunk for i, chunk in enumerate(y)}


def learner_parent(parent, output, stage):
    if (output / "trial.json").exists():
        return
    m = read(parent / "trial.json")
    l = m["layout"]
    a = load_array(parent / "trajectory.npz")
    r = m["root_frames"][stage]
    states = load_array(parent / "checkpoints.npz")
    s = Scene(l)
    s.restore(states[stage])
    tr = Trace(s)
    tr.rows.clear()
    end = r + 2 * HORIZON_EXEC
    for j in range(2):
        obs = (
            {k: v[: r + 1] for k, v in a.items()} if j == 0 else join(a, tr.series(), r)
        )
        y, _ = proposals(
            l,
            obs,
            len(obs["time"]) - 1,
            l["seed"] * 30000 + r * 5 + j + GROUPS.index(l["target"]),
        )
        for i, cmd in enumerate(y[0, :HORIZON_EXEC]):
            k = r + 1 + j * HORIZON_EXEC + i
            tr.tick(a["phase"][k], cmd[:3], cmd[4], cmd[3])
    new_state = s.state()
    for k in range(end + 1, len(a["time"])):
        cmd = a["command"][k]
        s.d.ctrl[:] = a["ctrl"][k]
        mj.mj_step(s.model, s.d, nstep=SUBSTEPS)
        mj.mj_forward(s.model, s.d)
        tr.yaw = float(cmd[3])
        tr.record(a["phase"][k], cmd[:3], cmd[4])
    full = join(a, tr.series(), r)
    result = evaluate(l, m["teacher"], full)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "trajectory.npz", **full)
    np.savez(output / "checkpoints.npz", **{stage: new_state})
    dump(
        output / "trial.json",
        dict(
            layout=l,
            teacher=m["teacher"],
            root_frames={stage: end},
            results=result,
            variant="two_unsteered_motor_decisions",
            root_parent=str(parent.relative_to(ROOT)),
            parent_frame=r,
            executed_prefixes=[HORIZON_EXEC, HORIZON_EXEC],
            dt=0.04,
        ),
    )


def selected(role):
    if role == "test":
        from paired_eval import orders

        read(ROOT / "frozen_test/freeze.json")
        index = ROOT / "assessment_index.jsonl"
        chosen = orders([json.loads(line) for line in index.read_text().splitlines()])
        tasks = []
        for regime in (
            "familiar_layout_new_combo",
            "new_layout_seen_combo",
            "new_layout_new_combo",
        ):
            subset = sorted(
                (r for r in chosen if r["role"] == regime), key=lambda r: r["board"]
            )
            if len(subset) < 24:
                raise ValueError(f"Missing registered boards for {regime}")
            tasks.extend(dict(r, role="test") for r in subset[:24])
        return tasks
    rows = [
        r
        for r in index_rows()
        if r["role"] == role and r["training_pair_qualified"] and r["success"]
    ]
    by_board = {}
    for r in rows:
        by_board.setdefault(r["board"], []).append(r)
    rng = np.random.default_rng(54319 if role == "train" else 54320)
    limit = 120 if role == "train" else 24
    seeds = rng.permutation(sorted(by_board))[:limit]
    tasks = []
    for seed in seeds:
        eligible = by_board[seed]
        for i in rng.permutation(len(eligible))[:2]:
            tasks.append(eligible[i])
    return tasks


def one(row):
    seed = row["board"]
    g = row["target"]
    role = row["role"]
    p = ROOT / row["path"]
    stage = ("pre_seat", "insert_release", "compact_release")[
        (seed + GROUPS.index(g)) % 3
    ]
    reached = ROOT / "reached" / role / str(seed) / g
    learner_parent(p, reached, stage)
    side = "left" if (seed + GROUPS.index(g)) % 2 else "right"
    kinds = (
        "reference",
        "small_" + side,
        "low_cross_" + side,
        "sweep_left",
        "sweep_right",
        "contact_" + side,
    )
    for origin, parent in (("teacher", p), ("reached", reached)):
        base = ROOT / "branches" / role / str(seed) / g / origin
        branch_layout(
            parent, base / "controlled", roots=(stage,), controlled_kinds=kinds
        )
        branch_layout(parent, base / "motor", proposer=draws, roots=(stage,))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument(
        "--role", choices=["train", "validation", "test", "both"], default="both"
    )
    ns = ap.parse_args()
    roles = ("validation", "train") if ns.role == "both" else (ns.role,)
    tasks = [r for role in roles for r in selected(role)]
    with ProcessPoolExecutor(max_workers=ns.workers, initializer=networks) as pool:
        for i, _ in enumerate(pool.map(one, tasks), 1):
            if i % 24 == 0 or i == len(tasks):
                print("branched", i, "/", len(tasks), flush=True)
