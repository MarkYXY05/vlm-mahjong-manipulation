"""Counterfactual action chunks from real held states with a shared continuation."""

import json
from pathlib import Path
import mujoco as mj
import numpy as np
from episodes import Trace, STEP, OPEN, CLOSED, evaluate, falls, dump
from scene import Scene, TABLE, HEIGHT, WIDTH, SUBSTEPS

K = 36
OBSERVE = 25
KINDS = (
    "reference",
    "small_left",
    "small_right",
    "low_cross_left",
    "low_cross_right",
    "premature_withdraw",
    "sweep_left",
    "sweep_right",
    "contact_left",
    "contact_right",
)


def modified_commands(nominal, start, kind, rng):
    a = nominal.copy()
    n = len(a)
    sign = -1 if kind.endswith("left") else 1
    scale = float(rng.uniform(0.88, 1.12))
    for j in range(n):
        u = (j + 1) / n
        rise = np.sin(np.pi * u)
        if kind.startswith("small"):
            a[j, 0] += sign * 0.0022 * scale * rise
            a[j, 1] += 0.001 * rise
        elif kind.startswith("low_cross"):
            # Delayed opening while the partially closed pads move sideways.
            a[j, 0] = start[0] + sign * 0.038 * scale * min(u / 0.74, 1)
            a[j, 1] = start[1] + 0.009 * scale * min(u / 0.74, 1)
            a[j, 2] = start[2] + 0.007 * min(u / 0.38, 1)
            a[j, 4] = CLOSED if u < 0.6 else OPEN
        elif kind == "premature_withdraw":
            a[j, 2] = start[2] + 0.042 * scale * min(u / 0.55, 1)
            a[j, 1] = start[1] + 0.018 * scale * u
            a[j, 4] = CLOSED if u < 0.42 else OPEN
        elif kind.startswith("sweep"):
            # An early oblique exit sweeps a finger across the adjacent tile.
            knots = (
                np.array(
                    [
                        [0, 0, 0],
                        [0, 0.031, 0.021],
                        [sign * 0.034, 0.032, 0.021],
                        [sign * 0.034, -0.033, 0.021],
                        [sign * 0.038, -0.039, 0.030],
                    ]
                )
                * scale
            )
            times = [0, 0.22, 0.47, 0.80, 1]
            a[j, :3] = start[:3] + [np.interp(u, times, knots[:, d]) for d in range(3)]
            a[j, 4] = OPEN
        elif kind.startswith("contact"):
            # Stress control: withdraw over the adjacent piece, then cut the
            # corner before clearing the upper part of that piece.
            dx = sign * (0.043 if sign < 0 else 0.033)
            zhigh = TABLE + 0.078
            zpush = TABLE + 0.031
            knots = np.array(
                [
                    [start[0], start[1], start[2]],
                    [start[0], start[1] + 0.045, zhigh],
                    [start[0] + dx, start[1] + 0.042, zhigh],
                    [start[0] + dx, start[1] + 0.041, zpush],
                    [start[0] + dx, start[1] - 0.052 * scale, zpush],
                    [start[0] + dx, start[1] - 0.052 * scale, zhigh],
                ]
            )
            times = [0, 0.20, 0.33, 0.54, 0.82, 1]
            a[j, :3] = [np.interp(u, times, knots[:, d]) for d in range(3)]
            a[j, 4] = OPEN if u < 0.2 else CLOSED
    return a


def phase_value(layout, name, a, k):
    ids = [o["id"] for o in layout["objects"]]
    t = layout["target"]
    x = a["tile_xyz"][k]
    l, i, r = [ids.index(v) for v in [t + "_3", "incoming_4", t + "_5"]]
    ref = next(o["xy"] for o in layout["objects"] if o["id"] == t + "_5")
    if name == "compact_release":
        d = np.array(
            [x[i, 0] - x[l, 0] - 0.0328, x[r, 0] - x[i, 0] - 0.0328, x[i, 1] - x[l, 1]]
        )
        j = l
    else:
        d = np.array(
            [
                x[i, 0] - (ref[0] - 0.0328),
                x[i, 1] - ref[1],
                x[i, 2] - (TABLE + HEIGHT / 2),
            ]
        )
        j = i
    distance = np.linalg.norm(d)
    position = float(np.exp(-distance / 0.020))
    open_amount = float(
        np.clip((a["qpos"][k, 7] + a["qpos"][k, 8] - 0.021) / 0.028, 0, 1)
    )
    standing = bool(a["base_on_table"][k, j] and not a["side_support"][k, j])
    return 0.55 * position + 0.25 * float(standing) + 0.20 * open_amount


def join(prefix, suffix, r):
    return {
        k: np.concatenate((v[: r + 1], suffix[k]), axis=0) for k, v in prefix.items()
    }


def load_full(branch_npz):
    file = Path(branch_npz)
    meta = json.loads((file.parent / "root.json").read_text())
    parent = (file.parent / meta["parent"]).resolve()
    with np.load(parent / "trajectory.npz", allow_pickle=False) as z, np.load(
        file, allow_pickle=False
    ) as b:
        return join(z, b, meta["frame"]), json.loads(
            (parent / "trial.json").read_text()
        )


def branch_layout(parent, folder, proposer=None, roots=None, controlled_kinds=KINDS):
    from os.path import relpath

    parent = Path(parent)
    folder = Path(folder)
    meta = json.loads((parent / "trial.json").read_text())
    layout = meta["layout"]
    spec = meta["teacher"]
    s = Scene(layout)
    with np.load(parent / "trajectory.npz") as z:
        orig = dict(z)
    reference = orig["command"]
    frames = len(reference)
    if roots is None:
        roots = ("insert_release", "compact_release")
        if layout["seed"] % 3 == 0:
            roots += ("pre_seat",)
    with np.load(parent / "checkpoints.npz") as z:
        states = dict(z)
    for root in roots:
        r = meta["root_frames"][root]
        dest = folder / root
        dest.mkdir(parents=True, exist_ok=True)
        supplied = None if proposer is None else proposer(layout, orig, r)
        kinds = controlled_kinds if supplied is None else tuple(supplied)
        metadata = dict(
            seed=layout["seed"],
            root=root,
            frame=r,
            K=K,
            parent=relpath(parent, dest),
            source="controlled" if supplied is None else "frozen_diffusion_pilot",
        )
        manifest = dest / "root.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if any(previous.get(k, v) != v for k, v in metadata.items()):
                raise ValueError(f"Incompatible saved branch configuration at {dest}")
        dump(manifest, metadata)
        for t, kind in enumerate(kinds):
            path = dest / (kind + ".npz")
            label = dest / (kind + ".json")
            if path.exists() and label.exists():
                continue
            s.restore(states[root])
            tr = Trace(s)
            tr.rows.clear()
            chunk = (
                supplied[kind]
                if supplied is not None
                else modified_commands(
                    reference[r + 1 : r + 1 + K],
                    reference[r],
                    kind,
                    np.random.default_rng([layout["seed"], r, t]),
                )
            )
            for n in range(r + 1, frames):
                h = n - r - 1
                cmd = chunk[h] if h < K else reference[n]
                if h < K and kind != "reference":
                    s.step(cmd[:3], cmd[4], cmd[3])
                else:
                    s.d.ctrl[:] = orig["ctrl"][n]
                    mj.mj_step(s.model, s.d, nstep=SUBSTEPS)
                    mj.mj_forward(s.model, s.d)
                tr.yaw = float(cmd[3])
                tr.record(orig["phase"][n], cmd[:3], cmd[4])
            suffix = tr.series()
            a = join(orig, suffix, r)
            result = evaluate(layout, spec, a)
            f = falls(a)
            end = min(r + K, frames - 1)
            delayed = min(end + OBSERVE, frames - 1)
            new = lambda k: [s.names[j] for j in np.flatnonzero(f[k] & ~f[r])]
            ref_error = None
            if kind == "reference":
                ref_error = float(
                    np.max(np.abs(suffix["qpos"] - orig["qpos"][r + 1 :]))
                )
                if ref_error > 1e-6:
                    raise ValueError(
                        f"Reference replay divergence: {layout['seed']} {root} {ref_error}"
                    )
            np.savez_compressed(path, **suffix)
            baseline = phase_value(layout, root, a, r)
            dump(
                label,
                dict(
                    kind=kind,
                    root_frame=r,
                    chunk_frames=K,
                    delayed_frames=OBSERVE,
                    after_chunk=phase_value(layout, root, a, end),
                    before_chunk=baseline,
                    delta_progress=phase_value(layout, root, a, end) - baseline,
                    delayed_progress=phase_value(layout, root, a, delayed),
                    fallen_before=[s.names[j] for j in np.flatnonzero(f[r])],
                    new_fallen_chunk=new(end),
                    new_fallen_delayed=new(delayed),
                    new_fallen_terminal=new(-1),
                    parent_replay_max_qpos_error=ref_error,
                    results=result,
                ),
            )
    return folder


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("parent", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    branch_layout(args.parent, args.folder)
