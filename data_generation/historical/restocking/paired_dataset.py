"""Independent physical boards, compositional orders and auditable full trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import re
import time

import numpy as np
from episodes import dump, save_at, evaluate
from audit import integrity
from paths import DATA
from scene import GROUPS, WIDTH, DEPTH, HEIGHT, TABLE

ROOT = DATA / "outputs/ttg_paired_v2"
SETS = {
    "development": (210000, 6),
    "training": (220000, 240),
    "calibration": (230000, 36),
    "new_layout": (240000, 48),
}
WITHHELD = ("back_blue", "front_gold")
PROGRAMS = tuple("name_" + g for g in GROUPS) + tuple(
    d + "_" + g for g in GROUPS for d in ("front", "back")
)
END = " Insert the incoming four between its three and five. Open space if needed, park an obstructing six on the white square, close the row and return the six. Keep every tile standing."


def read(path):
    return json.loads(path.read_text())


def program_text(program):
    op, g = program.split("_")
    if op == "name":
        return f"Restock the {g}-marked row." + END
    side = "nearer to" if op == "front" else "farther from"
    return (
        f"Exclude the {g} row. Of the other two rows, restock the one {side} the incoming edge."
        + END
    )


def parse(text, markers):
    direct = re.match(r"Restock the (red|blue|gold)-marked row\.", text)
    if direct:
        return direct.group(1)
    m = re.match(
        r"Exclude the (red|blue|gold) row\. Of the other two rows, restock the one (nearer to|farther from) the incoming edge\.",
        text,
    )
    if m is None:
        raise ValueError(text)
    valid = [g for g in markers if g != m[1]]
    return (min if m[2] == "nearer to" else max)(valid, key=lambda g: markers[g][1])


def physical(seed):
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(GROUPS))
    modes = list(rng.permutation(["direct", "widen", "park"]))
    mid = float(rng.uniform(-0.010, 0.010))
    ys = (mid - rng.uniform(0.101, 0.134), mid, mid + rng.uniform(0.101, 0.134))
    obs = []
    markers = {}
    props = {}
    for i, g in enumerate(order):
        mode = modes[i]
        y = float(ys[i])
        x = float(rng.uniform(0.450, 0.524))
        gap = float(
            rng.uniform(0.038, 0.057)
            if mode == "direct"
            else rng.uniform(0.022, 0.0305)
        )
        left = x - WIDTH - gap
        six = (
            (x - 0.082 + rng.uniform(-0.0025, 0.0025), y + rng.uniform(0.023, 0.026))
            if mode == "park"
            else (left - rng.uniform(0.052, 0.063), y + rng.uniform(-0.004, 0.004))
        )
        if mode == "widen":
            six = (min(six[0], x - 0.123 - 0.5 * (gap - 0.022)), six[1])
        points = [(3, left, y), (5, x, y), (6, *six)]
        if rng.random() < 0.5:
            points.append((7, x + rng.uniform(0.034, 0.044), y))
        markers[g] = [x - 0.025, y - 0.041]
        for rank, px, py in points:
            obs.append(
                dict(
                    id=f"{g}_{rank}",
                    group=g,
                    rank=rank,
                    xy=[float(px), float(py + rng.uniform(-0.002, 0.002))],
                    yaw=float(rng.uniform(-0.048, 0.048)),
                )
            )
        props[g] = dict(
            mode=mode, net_gap_m=gap, anchor_x_m=x, row_y_m=y, tile_count=len(points)
        )
    obs.sort(key=lambda o: (GROUPS.index(o["group"]), o["rank"]))
    # Coordinates vary independently of the target and of all instruction strings.
    ix = float(rng.uniform(0.332, 0.528))
    iy = float(rng.uniform(-0.222, -0.172))
    obs.append(
        dict(
            id="incoming_4",
            group="incoming",
            rank=4,
            xy=[ix, iy],
            yaw=float(rng.uniform(-0.062, 0.062)),
        )
    )
    return dict(
        seed=seed,
        objects=obs,
        markers=markers,
        parking=[0.355, 0.188],
        front_order=order,
        physical_conditions=props,
        incoming="incoming_4",
        width=WIDTH,
        depth=DEPTH,
        height=HEIGHT,
        table_z=TABLE,
    )


def answer(board, program):
    op, g = program.split("_")
    if op == "name":
        return g
    valid = [color for color in board["front_order"] if color != g]
    return valid[0 if op == "front" else -1]


def tickets(seed, split):
    board = physical(seed)
    start = SETS[split][0]
    idx = seed - start
    held = WITHHELD[idx % 2]
    reserved_target = (
        answer(board, held)
        if (split == "new_layout" or (split == "training" and idx < 48))
        else None
    )
    out = {}
    for j, g in enumerate(GROUPS):
        allowed = [p for p in PROGRAMS if p not in WITHHELD and answer(board, p) == g]
        if g == reserved_target:
            role = (
                "new_layout_new_combo"
                if split == "new_layout"
                else "familiar_layout_new_combo"
            )
            chosen = held
            aliases = [held]
        else:
            role = {
                "training": "train",
                "calibration": "validation",
                "new_layout": "new_layout_seen_combo",
                "development": "development",
            }[split]
            chosen = allowed[(seed + j) % len(allowed)]
            aliases = allowed
        layout = dict(
            board,
            target=g,
            blocker=g + "_6",
            requested_slot=[g + "_3", g + "_5"],
            protected=[
                o["id"]
                for o in board["objects"]
                if o["id"] not in (g + "_3", g + "_6", "incoming_4")
            ],
            instruction=program_text(chosen),
            program=chosen,
            eligible_programs=aliases,
            role=role,
        )
        assert all(parse(program_text(p), board["markers"]) == g for p in aliases)
        out[g] = layout
    return out


def directory(split, seed):
    return ROOT / "paired_boards" / split / str(seed)


def certify(split, seed):
    base = directory(split, seed)
    jobs = tickets(seed, split)
    board = physical(seed)
    dump(base / "physical.json", board)
    ref = None
    destinations = {}
    accepted = []
    data = []
    for g, layout in jobs.items():
        p = base / g
        info = read(p / "trial.json")
        with np.load(p / "trajectory.npz", allow_pickle=False) as z:
            a = dict(z)
        integrity(a)
        assert info["layout"] == layout
        assert evaluate(layout, info["teacher"], a) == info["results"]
        initial = a["qpos"][0]
        final = a["tile_xyz"][-1, -1, :2]
        assert all(info["layout"][k] == v for k, v in board.items())
        if ref is None:
            ref = initial.copy()
        assert np.array_equal(initial, ref)
        res = info["results"]
        mode = board["physical_conditions"][g]["mode"]
        assert info["teacher"]["park"] == (mode == "park")
        assert info["teacher"]["widen"] == (mode in ("widen", "park"))
        assert res["requires_parking"] == (mode == "park")
        assert ("park_approach" in a["phase"]) == (mode == "park")
        assert ("open_approach" in a["phase"]) == (mode != "direct")
        if res["order_success"]:
            for val in destinations.values():
                assert np.linalg.norm(val - final) > 0.065
            destinations[g] = final
            accepted.append(g)
        data.append(
            dict(
                board=seed,
                target=g,
                role=layout["role"],
                program=layout["program"],
                aliases=layout["eligible_programs"],
                mode=board["physical_conditions"][g]["mode"],
                success=res["order_success"],
                fallen=res["fallen"],
                frames=res["frames"],
                path=str(p.relative_to(ROOT)),
                initial_image=str((base / "initial_marks.jpg").relative_to(ROOT)),
            )
        )
    for row in data:
        row["pair_qualified"] = len(accepted) >= 2
    dump(
        base / "certificate.json",
        dict(
            seed=seed, accepted_targets=accepted, rows=data, shared_initial_state=True
        ),
    )
    return data


def collect_board(item):
    split, seed = item
    base = directory(split, seed)
    base.mkdir(parents=True, exist_ok=True)
    for g, layout in tickets(seed, split).items():
        if not (base / g / "trial.json").exists():
            save_at(
                seed,
                base / g,
                layout=layout,
                selected_group=parse(layout["instruction"], layout["markers"]),
            )
    return certify(split, seed)


def initial_image(item, verify_saved=False):
    from media import Camera, paint_ids

    split, seed = item
    base = directory(split, seed)
    layouts = tickets(seed, split)
    rgb0 = None
    for g in GROUPS:
        cam = Camera(layouts[g])
        try:
            with np.load(base / g / "trajectory.npz") as z:
                raw = cam.frame(z["qpos"][0])
            pixels = np.asarray(raw)
            if rgb0 is None:
                rgb0 = pixels.copy()
                marked, ids = paint_ids(cam, raw)
                for img, name in (
                    (raw, "initial_rgb.jpg"),
                    (marked, "initial_marks.jpg"),
                ):
                    if verify_saved:
                        encoded = BytesIO()
                        img.save(encoded, format="JPEG", quality=94)
                        if encoded.getvalue() != (base / name).read_bytes():
                            raise ValueError(
                                f"Saved image differs on board {seed}: {name}"
                            )
                    else:
                        img.save(base / name, quality=94)
            else:
                assert np.array_equal(pixels, rgb0)
        finally:
            cam.close()
    if verify_saved:
        assert read(base / "camera.json")["object_marks"] == ids
        return seed
    dump(
        base / "camera.json",
        dict(bitwise_equal_rgb=True, object_marks=ids, goals=list(GROUPS)),
    )
    return seed


def negatives(item):
    split, seed = item
    tasks = tickets(seed, split)
    # Only admitted training / calibration goals feed fitting. Evaluation follows its own recipe.
    usable = [
        g
        for g, l in tasks.items()
        if l["role"] in ("train", "validation", "development")
    ]
    if not usable:
        return seed
    controls = []
    for g in usable:
        mode = tasks[g]["physical_conditions"][g]["mode"]
        if mode == "park":
            controls.extend([(g, "skip_park"), (g, "skip_restore")])
    g = usable[seed % len(usable)]
    controls.extend([(g, "wrong_target"), (g, "skip_compact")])
    for g, variant in controls:
        l = tasks[g]
        p = ROOT / "order_controls" / split / str(seed) / g / variant
        if (p / "trial.json").exists():
            continue
        # Never execute a reserved goal on a familiar-board test row for training negatives.
        wrong = [h for h in usable if h != g]
        chosen = wrong[0] if variant == "wrong_target" else g
        save_at(seed, p, variant=variant, layout=l, selected_group=chosen)
    return seed


def run(which, split, workers):
    if split == "new_layout" and not (ROOT / "frozen_test/freeze.json").is_file():
        raise RuntimeError("Freeze the fitted weights before opening new-layout cases.")
    start, count = SETS[split]
    if which == "errors":
        count = min(
            count,
            {"development": 6, "training": 72, "calibration": 12, "new_layout": 0}[
                split
            ],
        )
    tasks = [(split, k) for k in range(start, start + count)]
    if which in ("image", "recheck_images"):
        for i, item in enumerate(tasks):
            deadline = time.monotonic() + 600
            while not (directory(*item) / "certificate.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Waiting for full-trajectory checks on {item}")
                time.sleep(1)
            if which == "recheck_images":
                initial_image(item, verify_saved=True)
            elif not (directory(*item) / "camera.json").exists():
                initial_image(item)
            if (i + 1) % 60 == 0:
                print(which, split, i + 1, flush=True)
        if which == "recheck_images":
            dump(
                ROOT / f"camera_audit_{split}.json",
                dict(
                    boards=count,
                    independently_constructed_scenes=3 * count,
                    matched_saved_rgb_and_marks=count,
                    seed_range=[start, start + count - 1],
                ),
            )
        return
    fn = collect_board if which == "collect" else negatives
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(fn, tasks), 1):
            if i % 40 == 0 or i == len(tasks):
                print(which, split, i, flush=True)


def index(splits, filename):
    rows = []
    for split in splits:
        start, n = SETS[split]
        for seed in range(start, start + n):
            base = directory(split, seed)
            cert = read(base / "certificate.json")
            assert read(base / "camera.json")["bitwise_equal_rgb"]
            entries = cert["rows"]
            # Protect the task-only holdout: its feasibility and outcome cannot
            # decide whether a familiar board is eligible for motor training.
            admissible = sum(
                r["success"] for r in entries if r["role"] in ("train", "validation")
            )
            for row in entries:
                row["training_pair_qualified"] = admissible >= 2
            rows.extend(entries)
    assert len({(r["board"], r["target"]) for r in rows}) == len(rows)
    assert not any(
        set(r["aliases"]) & set(WITHHELD)
        for r in rows
        if r["role"] in ("train", "validation")
    )
    train = {(r["board"], r["target"]) for r in rows if r["role"] == "train"}
    assert all(
        (r["board"], r["target"]) not in train for r in rows if "new_combo" in r["role"]
    )
    (ROOT / filename).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(
        filename,
        len(rows),
        "eligible successes",
        sum(r["success"] and r["pair_qualified"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "step", choices=["collect", "image", "recheck_images", "errors", "index"]
    )
    ap.add_argument("split", choices=SETS, nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--file", default="index.jsonl")
    args = ap.parse_args()
    if args.step == "index":
        index(args.split, args.file)
    else:
        for split in args.split:
            run(args.step, split, args.workers)
