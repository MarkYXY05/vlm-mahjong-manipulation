"""Resume independent layouts with preassigned split membership."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from episodes import save_trial, dump
from scene import OUTPUT

# Ranges are multiples of the six target-by-corridor combinations.
SPLITS = {"train": (72000, 144), "validation": (84000, 36)}
CRITIC_COUNTS = {"train": 36, "validation": 12}


def collect(item):
    kind, split, seed = item
    parent = OUTPUT / "motor" / split
    out = parent / str(seed)
    if kind == "motor":
        if not (out / "trial.json").exists():
            save_trial(seed, parent)
    else:
        from branches import branch_layout

        folder = OUTPUT / "critic" / split / str(seed)
        branch_layout(out, folder)
    return [kind, split, seed]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["motor", "critic"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for split, (start, count) in SPLITS.items():
        if args.kind == "critic":
            count = CRITIC_COUNTS[split]
        tasks.extend((args.kind, split, s) for s in range(start, start + count))
    if args.kind == "motor":
        dump(
            OUTPUT / "split_plan.json",
            {
                "train": list(range(72000, 72144)),
                "validation": list(range(84000, 84036)),
                "reserved_unopened_blind": list(range(96000, 96060)),
                "critic_seeds": {
                    k: list(range(SPLITS[k][0], SPLITS[k][0] + n))
                    for k, n in CRITIC_COUNTS.items()
                },
            },
        )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, item in enumerate(pool.map(collect, tasks), 1):
            if n == 1 or n % 12 == 0 or n == len(tasks):
                print(n, "/", len(tasks), item, flush=True)


if __name__ == "__main__":
    main()
