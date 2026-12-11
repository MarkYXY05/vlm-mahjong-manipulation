"""Same physical board, three different legitimate instructions; matched skip-park control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from scene import OUTPUT, GROUPS, make_layout
from episodes import save_at


def matched_layout(board, target):
    # Sample each rack independently before assigning the language goal. All rows
    # contain a three, a five and a six; at least one corridor is initially blocked.
    rows = {}
    for j, g in enumerate(GROUPS):
        subseed = 6 * board + 2 * j + ((board + j) % 2)
        rows[g] = make_layout(subseed)
    l = rows[target].copy()
    l["seed"] = board
    l["layout_family"] = "three_orders_one_board"
    l["objects"] = [o for g in GROUPS for o in rows[g]["objects"] if o["group"] == g]
    l["objects"] += [rows["red"]["objects"][-1]]
    l["markers"] = {g: rows[g]["markers"][g] for g in GROUPS}
    l["protected"] = [
        o["id"]
        for o in l["objects"]
        if o["id"] not in (l["requested_slot"][0], l["blocker"], l["incoming"])
    ]
    return l


def one(item):
    split, seed, group = item
    parent = (
        OUTPUT / "matched_orders" / split / str(seed) / group
        if group
        else OUTPUT / "skip_parking" / split / str(seed)
    )
    if not (parent / "trial.json").exists():
        save_at(
            seed,
            parent,
            "teacher" if group else "skip_park",
            matched_layout(seed, group) if group else None,
        )
    return parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", action="store_true")
    args = ap.parse_args()
    paired = [
        (split, seed, g)
        for split, start, count in (("train", 90000, 12), ("validation", 93000, 6))
        for seed in range(start, start + count)
        for g in GROUPS
    ]
    if args.images:
        from media import pairs

        for split, seed, g in paired:
            parent = OUTPUT / "matched_orders" / split / str(seed) / g
            dest = OUTPUT / "vlm_matched" / split / str(seed) / g
            label = dest / "grounding.json"
            if (
                not label.exists()
                or json.loads(label.read_text()).get("marker_version") != 3
            ):
                pairs(parent, dest)
        return
    tasks = paired + [("validation", seed, None) for seed in range(84001, 84024, 2)]
    with ProcessPoolExecutor(max_workers=4) as p:
        for i, _ in enumerate(p.map(one, tasks), 1):
            if i % 12 == 0 or i == len(tasks):
                print(i, "/", len(tasks), flush=True)


if __name__ == "__main__":
    main()
