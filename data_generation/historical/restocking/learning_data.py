"""Build state-before/action-after windows; one split per whole layout and its branches."""

from pathlib import Path
import json
import numpy as np
from branches import K
from scene import OUTPUT, TABLE, HEIGHT
from episodes import dump

MAX_OBJECTS = 13
PHASES = ("inspect", "park", "open", "insert", "compact", "restore", "end")


def observation_series(layout, a):
    p = a["tile_xyz"]
    q = a["tile_quat"]
    ee = a["ee_xyz"]
    count, nobj = p.shape[:2]
    names = [x["id"] for x in layout["objects"]]
    left, right = layout["requested_slot"]
    t = layout["target"]
    start = np.array([o["xy"] for o in layout["objects"]])
    goal = np.array(
        [
            start[names.index(right), 0] - 0.0328,
            np.mean(start[[names.index(left), names.index(right)], 1]),
            TABLE + HEIGHT / 2,
        ]
    )
    lag = np.maximum(np.arange(count) - 3, 0)
    roles = np.array(
        [
            [
                float(n == left),
                float(n == right),
                float(n == layout["blocker"]),
                float(n == layout["incoming"]),
                float(n in layout["protected"]),
                float(o["group"] == t),
            ]
            for n, o in zip(names, layout["objects"])
        ]
    )
    ob = np.concatenate(
        (
            (p - ee[:, None, :]) * 10,
            (p - goal) * 10,
            (p - p[lag]) * 35,
            q,
            np.broadcast_to(roles, (count, nobj, roles.shape[1])),
        ),
        axis=2,
    ).astype("f4")
    obj = np.zeros((count, MAX_OBJECTS, ob.shape[-1]), dtype="f4")
    obj[:, :nobj] = ob
    mask = np.arange(MAX_OBJECTS) < nobj
    h = [str(n).split("_")[0] for n in a["phase"]]
    h = [
        (
            "insert"
            if v == "observe"
            else "end" if v == "final" else v if v in PHASES else "inspect"
        )
        for v in h
    ]
    phase = np.array([PHASES.index(v) for v in h])
    same = np.r_[False, phase[1:] == phase[:-1]]
    last = np.maximum.accumulate(np.where(same, 0, np.arange(count)))
    time = (np.arange(count) - last) * 0.04
    delta_cmd = (a["command"][:, :3] - ee) * 15
    ctx = np.column_stack(
        (
            (ee - [0.45, 0, 0.16]) * 8,
            a["qpos"][:, :7] / 2,
            a["qpos"][:, 7:9] * 25,
            delta_cmd,
            a["command"][:, 3] / 1.57,
            a["command"][:, 4] / 172,
            (goal - ee) * 8,
            (np.array(layout["parking"]) - ee[:, :2]) * 8,
            (start[names.index(layout["blocker"])] - ee[:, :2]) * 8,
            np.eye(len(PHASES))[phase],
            np.minimum(time, 30) / 12,
        )
    ).astype("f4")
    return obj, mask, ctx


def encode_action(cmd, ee, yaw):
    result = np.asarray(cmd, dtype="f4").copy()
    result[..., :3] = (result[..., :3] - ee) / 0.09
    result[..., 3] = (result[..., 3] - yaw) / 1.57
    result[..., 4] = result[..., 4] / 86 - 1
    return result


def decode_action(y, xyz, yaw):
    a = y.copy()
    a[:, :3] = xyz + np.clip(a[:, :3], -2.2, 2.2) * 0.09
    a[:, :3] = np.clip(a[:, :3], [0.26, -0.255, TABLE + 0.016], [0.66, 0.25, 0.5])
    a[:, 3] = np.clip(yaw + 1.57 * np.clip(a[:, 3], -1, 1), -0.12, 1.70)
    a[:, 4] = np.clip((a[:, 4] + 1) * 86, 0, 172)
    return a


def windows(split):
    parts = {k: [] for k in ("objects", "mask", "context", "actions", "seed", "frame")}
    for trial in sorted((OUTPUT / "motor" / split).glob("*/trial.json")):
        info = json.loads(trial.read_text())
        if not info["results"]["order_success"]:
            continue
        with np.load(trial.parent / "trajectory.npz") as z:
            a = dict(z)
        obj, mask, ctx = observation_series(info["layout"], a)
        ids = np.arange(0, len(ctx) - K, 4)
        cmd = a["command"][ids[:, None] + np.arange(1, K + 1)]
        actions = encode_action(
            cmd, a["ee_xyz"][ids, None, :], a["command"][ids, None, 3]
        )
        for k, v in dict(
            objects=obj[ids],
            mask=np.broadcast_to(mask, (len(ids), len(mask))),
            context=ctx[ids],
            actions=actions,
            seed=np.full(len(ids), info["layout"]["seed"]),
            frame=ids,
        ).items():
            parts[k].append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def critic_rows(split, sources):
    rows = []
    cache = {}
    for source in sources:
        for rootfile in sorted((OUTPUT / source / split).glob("*/*/root.json")):
            root = json.loads(rootfile.read_text())
            s = root["seed"]
            frame = root["frame"]
            if s not in cache:
                p = (rootfile.parent / root["parent"]).resolve()
                info = json.loads((p / "trial.json").read_text())
                with np.load(p / "trajectory.npz") as z:
                    a = dict(z)
                ob, mask, ctx = observation_series(info["layout"], a)
                names = [o["id"] for o in info["layout"]["objects"]]
                cache[s] = (ob, ctx, mask, a["ee_xyz"], a["command"][:, 3], names)
            ob, ctx, mask, ee, yaw, names = cache[s]
            for lab in sorted(rootfile.parent.glob("*.json")):
                if lab.name == "root.json":
                    continue
                m = json.loads(lab.read_text())
                with np.load(lab.with_suffix(".npz")) as z:
                    cmd = z["command"][:K]
                fall = np.zeros(MAX_OBJECTS, "f4")
                active = mask.copy()
                for n in m["new_fallen_delayed"]:
                    fall[names.index(n)] = 1
                for n in m["fallen_before"]:
                    active[names.index(n)] = False
                rows.append(
                    dict(
                        objects=ob[frame],
                        context=ctx[frame],
                        mask=mask.copy(),
                        active=active,
                        actions=encode_action(cmd, ee[frame], yaw[frame]),
                        risk=fall,
                        progress=np.float32(m["delayed_progress"] - m["before_chunk"]),
                        seed=s,
                        frame=frame,
                        source=source,
                        kind=lab.stem,
                        terminal_success=m["results"]["order_success"],
                    )
                )
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["motor", "critic"])
    ap.add_argument("--sources", nargs="+", default=["critic"])
    args = ap.parse_args()
    folder = OUTPUT / "training"
    folder.mkdir(exist_ok=True)
    for split in ("train", "validation"):
        data = (
            windows(split) if args.kind == "motor" else critic_rows(split, args.sources)
        )
        np.savez_compressed(folder / (args.kind + "_" + split + ".npz"), **data)
        print(
            args.kind, split, data["objects"].shape, data["actions"].shape, flush=True
        )


if __name__ == "__main__":
    main()
