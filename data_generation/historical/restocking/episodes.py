"""Physical demonstrations, simulator checkpoints and work-order scoring."""

import json
from pathlib import Path
import re

import numpy as np

from scene import (
    Scene,
    make_layout,
    OUTPUT,
    GROUPS,
    TABLE,
    HEIGHT,
    WIDTH,
    DEPTH,
    DT,
    SUBSTEPS,
)

STEP = DT * SUBSTEPS
OPEN, CLOSED = 172.0, 0.0
GRASP_HEIGHT = TABLE + 0.024
CLEAR_HEIGHT = TABLE + 0.117


def dump(path, data):
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def norm(x):
    return float(np.linalg.norm(x))


class Trace:
    def __init__(self, scene):
        self.s = scene
        self.rows = []
        self.roots = {}
        self.pos = scene.d.site_xpos[scene.site].copy()
        self.grip = float(scene.d.ctrl[7])
        self.yaw = 0.0
        self.record("read_order", self.pos, self.grip)

    def record(self, phase, target, grip):
        s = self.s
        tilt, support, base = s.support()
        self.rows.append(
            (
                s.d.time,
                phase,
                np.r_[target, self.yaw, grip],
                s.d.ctrl.copy(),
                s.d.qpos.copy(),
                s.d.qvel.copy(),
                s.d.xpos[s.bodies].copy(),
                s.d.xquat[s.bodies].copy(),
                s.d.site_xpos[s.site].copy(),
                tilt,
                support,
                base,
            )
        )

    def tick(self, phase, target, grip, yaw):
        self.s.step(target, grip, yaw)
        self.yaw = yaw
        self.pos = np.array(target)
        self.grip = grip
        self.record(phase, target, grip)

    def mark(self, key):
        self.roots[key] = (len(self.rows) - 1, self.s.state())

    def move(self, phase, xyz, grip=None, speed=0.155, hold=0.44, yaw=None):
        start = self.pos.copy()
        target = np.asarray(xyz, dtype=float)
        start_grip = self.grip
        if grip is None:
            grip = start_grip
        begin_yaw = self.yaw
        if yaw is None:
            yaw = begin_yaw
        n = max(
            1,
            int(
                np.ceil(
                    max(norm(target - start) / speed, abs(yaw - begin_yaw) / 1.8) / STEP
                )
            ),
        )
        for t in np.arange(1, n + 1) / n:
            f = t * t * (3 - 2 * t)
            self.tick(
                phase,
                start + f * (target - start),
                start_grip + (grip - start_grip) * f,
                begin_yaw + (yaw - begin_yaw) * f,
            )
        for _ in range(round(hold / STEP)):
            self.tick(phase, target, grip, yaw)

    def series(self):
        keys = (
            "time",
            "phase",
            "command",
            "ctrl",
            "qpos",
            "qvel",
            "tile_xyz",
            "tile_quat",
            "ee_xyz",
            "tilt_deg",
            "side_support",
            "base_on_table",
        )
        return {k: np.asarray(col) for k, col in zip(keys, zip(*self.rows))}


def select(layout, s, group=None):
    if group is None:
        group = next(
            g
            for g in GROUPS
            if re.search(r"\b" + g + r"-marked\b", layout["instruction"])
        )
    left, right, six = [f"{group}_{n}" for n in (3, 5, 6)]
    a, b, c = [s.pos(k)[:2] for k in (left, right, six)]
    gap = float(b[0] - a[0] - WIDTH)
    needs_open = gap < WIDTH + 0.004
    target_open = float(b[0] - 0.082)
    # Intersection of six with the swept footprint of the moving three.
    intersects = (
        target_open - WIDTH < c[0] < a[0] + WIDTH / 2 and abs(c[1] - a[1]) < 0.038
    )
    return dict(
        group=group,
        left=left,
        right=right,
        six=six,
        gap_m=gap,
        widen=bool(needs_open),
        park=bool(needs_open and intersects),
        open_x=target_open,
    )


def transfer(tr, name, xy, prefix, low=False, correction=0.0, release_controller=None):
    s = tr.s
    src = s.pos(name)[:2].copy()
    dst = np.array(xy).copy()
    tr.move(
        prefix + "_approach",
        [*src, CLEAR_HEIGHT],
        OPEN,
        yaw=np.pi / 2 if prefix in ("park", "restore") else 0.0,
    )
    tr.move(prefix + "_descend", [*src, GRASP_HEIGHT], OPEN, speed=0.080, hold=0.52)
    tr.move(prefix + "_grasp", [*src, GRASP_HEIGHT], CLOSED, hold=0.60)
    # For opening and closing, the finger pads guide the three along the table.
    z = GRASP_HEIGHT - 0.0002 if low else CLEAR_HEIGHT
    tr.move(prefix + "_lift", [*src, z], CLOSED, speed=0.09)
    tr.move(prefix + "_carry", [*dst, z], CLOSED, speed=0.078 if low else 0.18)
    if prefix == "insert":
        desired = dst.copy()
        dst += np.clip(desired - s.pos(name)[:2], -0.009, 0.009)
        tr.move(prefix + "_align", [*dst, z], CLOSED, speed=0.07)
        tr.mark("approach_slot")
    if correction:
        tr.move(
            prefix + "_offset",
            [dst[0], dst[1] + correction, GRASP_HEIGHT + 0.018],
            CLOSED,
            speed=0.09,
        )
        measured_xy = s.pos(name)[:2]
        corrected = tr.pos[:2] + desired - measured_xy
        dst = corrected
        tr.move(
            prefix + "_correct", [*corrected, GRASP_HEIGHT + 0.018], CLOSED, speed=0.055
        )
    if prefix == "insert":
        tr.move(prefix + "_entry", [*dst, GRASP_HEIGHT + 0.014], CLOSED, speed=0.075)
        tr.mark("pre_seat")
    # Rest the tile before opening the jaws; keep the pads above the tabletop.
    tr.move(prefix + "_seat", [*dst, GRASP_HEIGHT], CLOSED, speed=0.055, hold=0.56)
    if prefix in ("insert", "compact", "open", "park", "restore"):
        tr.mark(prefix + "_release")
    if release_controller is None:
        tr.move(prefix + "_release", [*dst, GRASP_HEIGHT], OPEN, hold=0.56)
    else:
        release_controller(tr, prefix)
    tr.move(prefix + "_withdraw", [*dst, CLEAR_HEIGHT], OPEN, speed=0.085)


def demonstrations(
    seed, variant="teacher", layout=None, selected_group=None, release_controller=None
):
    layout = make_layout(seed) if layout is None else layout
    s = Scene(layout)
    tr = Trace(s)
    tr.move("inspect", tr.pos, OPEN, hold=0.52)
    spec = select(layout, s, selected_group)
    l, r, c = spec["left"], spec["right"], spec["six"]
    left0, right0, six0 = [s.pos(k)[:2].copy() for k in (l, r, c)]
    if spec["park"] and variant != "skip_park":
        transfer(tr, c, layout["parking"], "park")
    if spec["widen"]:
        transfer(tr, l, [spec["open_x"], left0[1]], "open", low=True)
    tr.mark("space_ready")
    dst = np.array([right0[0] - 0.0328, (left0[1] + right0[1]) / 2])
    # A subset of successful teachers corrects a small approach offset while holding.
    correction = float((0.006 if seed % 4 == 0 else -0.006) if seed % 4 < 2 else 0.0)
    transfer(
        tr,
        "incoming_4",
        dst,
        "insert",
        correction=correction,
        release_controller=release_controller,
    )
    tr.move("observe_release", tr.pos, hold=0.68)
    if variant != "skip_compact":
        transfer(
            tr,
            l,
            [right0[0] - 0.0656, dst[1]],
            "compact",
            low=True,
            release_controller=release_controller,
        )
    if spec["park"] and variant not in ("skip_park", "skip_restore"):
        transfer(tr, c, six0, "restore")
    tr.move("final_settle", [0.47, -0.020, TABLE + 0.235], OPEN, hold=1.20)
    spec["correction_m"] = correction
    return layout, spec, tr


def falls(a):
    # A fleeting touch counts only if the distal side is supported for 3 frames.
    sup = a["side_support"]
    out = np.zeros_like(sup)
    out[2:] = sup[2:] & sup[1:-1] & sup[:-2]
    return np.maximum.accumulate(out, axis=0)


def evaluate(layout, spec, a):
    names = [o["id"] for o in layout["objects"]]
    n = names.index
    ini = np.array([o["xy"] for o in layout["objects"]])
    x = a["tile_xyz"]
    T = layout["target"]
    l, r, c, i = [n(k) for k in [T + "_3", T + "_5", T + "_6", "incoming_4"]]
    p = a["phase"]
    f = falls(a)
    entry_ix = int(np.flatnonzero(p == "insert_approach")[0] - 1)
    rel_ix = np.flatnonzero(p == "insert_release")
    obs_ix = np.flatnonzero(p == "observe_release")
    park = np.asarray(layout["parking"])
    selected = spec["group"] == T
    gap = float(x[entry_ix, r, 0] - x[entry_ix, l, 0] - WIDTH)
    parked = bool(
        np.max(np.abs(x[entry_ix, c, :2] - park)) <= 0.013
        and abs(x[entry_ix, c, 2] - TABLE - HEIGHT / 2) < 0.005
    )
    # Independently infer whether the commanded wide opening would sweep through six.
    required = bool(
        ini[r, 0] - ini[l, 0] - WIDTH < WIDTH + 0.004
        and ini[r, 0] - 0.082 - WIDTH < ini[c, 0] < ini[l, 0] + WIDTH / 2
        and abs(ini[c, 1] - ini[l, 1]) < 0.038
    )
    upright = lambda j, k: bool(not f[k, j] and a["base_on_table"][k, j])
    space = bool(
        selected
        and gap >= WIDTH + 0.002
        and abs(x[entry_ix, l, 1] - x[entry_ix, r, 1]) < DEPTH
        and all(upright(j, entry_ix) for j in (l, r))
        and (not required or parked)
    )

    def seated(k):
        xx = x[k]
        near = np.abs(
            xx[i, :2] - np.array([ini[r, 0] - 0.0328, (ini[l, 1] + ini[r, 1]) / 2])
        )
        # Actual support, stable after release, normal slot footprint and correct order.
        return bool(
            upright(i, k)
            and abs(xx[i, 2] - TABLE - HEIGHT / 2) < 0.0045
            and near[0] < 0.010
            and near[1] < 0.010
            and xx[l, 0] < xx[i, 0] < xx[r, 0]
        )

    off_grasp = bool(
        a["ctrl"][obs_ix[-1], 7] > 120
        and a["ee_xyz"][obs_ix[-1], 2] > x[obs_ix[-1], i, 2] + 0.040
    )
    insert = off_grasp and seated(int(obs_ix[-1])) and seated(-1)
    offsets = np.diff(x[-1, [l, i, r], 0]) - WIDTH
    compact = bool(
        np.all(offsets >= -0.002)
        and np.all(offsets <= 0.009)
        and np.ptp(x[-1, [l, i, r], 1]) < 0.012
    )
    returned = bool(
        np.all(np.abs(x[-1, c, :2] - ini[c]) < [0.012, 0.010]) and upright(c, -1)
    )
    # A displacement of an entire footprint leaves a protected position; wobble is allowed.
    protect = [n(k) for k in layout["protected"]]
    outside = np.any(
        np.abs(x[:, protect, :2] - ini[protect][None]) > np.array([WIDTH, DEPTH]),
        axis=2,
    )
    displaced = [names[protect[j]] for j in np.flatnonzero(np.any(outside, axis=0))]
    toppled = [names[j] for j in np.flatnonzero(f[-1])]
    unauthorized = bool(
        not required and np.any(np.abs(x[:, c, :2] - ini[c]) > np.array([WIDTH, DEPTH]))
    )
    stable = bool(np.max(np.linalg.norm(x[-10:] - x[-1:], axis=2)) < 0.002)
    violations = bool(toppled or displaced or unauthorized or (required and not parked))
    return dict(
        selected=selected,
        requires_parking=required,
        parked_at_entry=parked,
        space_ready=space,
        measured_gap_m=gap,
        insert_released_stable=insert,
        compacted=compact,
        blocker_returned=returned,
        settled=stable,
        fallen=toppled,
        protected_left_footprint=displaced,
        unauthorized_six_move=unauthorized,
        violation=violations,
        order_success=bool(
            space and insert and compact and returned and stable and not violations
        ),
        max_tilt_deg=np.max(a["tilt_deg"], axis=0).round(2).tolist(),
        entry_frame=entry_ix,
        release_frame=int(rel_ix[0]),
        frames=len(p),
    )


def save_trial(seed, parent, variant="teacher"):
    out = Path(parent) / str(seed)
    return save_at(seed, out, variant)


def save_at(
    seed,
    out,
    variant="teacher",
    layout=None,
    selected_group=None,
    release_controller=None,
):
    if (out / "trial.json").exists():
        raise FileExistsError(
            f"Completed attempt at {out}. Choose another output directory."
        )
    out.mkdir(parents=True, exist_ok=True)
    layout, spec, tr = demonstrations(
        seed, variant, layout, selected_group, release_controller
    )
    a = tr.series()
    result = evaluate(layout, spec, a)
    np.savez_compressed(out / "trajectory.npz", **a)
    np.savez(out / "checkpoints.npz", **{k: v[1] for k, v in tr.roots.items()})
    dump(
        out / "trial.json",
        dict(
            layout=layout,
            teacher=spec,
            results=result,
            root_frames={k: v[0] for k, v in tr.roots.items()},
            variant=variant,
            dt=STEP,
        ),
    )
    return seed, result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="+")
    ap.add_argument("--out", type=Path, default=OUTPUT / "development")
    ap.add_argument("--variant", default="teacher")
    args = ap.parse_args()
    for seed in args.seeds:
        print(save_trial(seed, args.out, args.variant), flush=True)
