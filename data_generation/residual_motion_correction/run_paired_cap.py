"""Run the registered 25 mm residual comparisons on the original VM."""
import argparse
import json
import os
from pathlib import Path

from collect_residual import read, run_episode


TRAIN_CASES = ("two-slot-train-013-a", "two-slot-train-014-a")
VALIDATION_CASES = ("two-slot-validation-004-a", "two-slot-validation-034-a",
                    "two-slot-validation-005-a")
CAP_M = 0.025


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("lane", choices=("interventions", "validation", "refined"))
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    base = args.batch.parent.parent
    original = base / "grasp_residual_nov29"
    resumed = args.batch.parent / "grasp_remaining"
    plan = read(original / "plan.json")
    entries = {e["case_id"]: e for e in plan["entries"]}
    cases = TRAIN_CASES if args.lane == "interventions" else VALIDATION_CASES
    out = args.batch / args.lane
    geom = out / "episodes" / "geometry"
    geom.mkdir(parents=True, exist_ok=True)
    for case in cases:
        source = (original if case in TRAIN_CASES else resumed) / "episodes" / "geometry" / case
        if not (source / "outcome.json").is_file():
            raise FileNotFoundError(source)
        reference = geom / case
        if not reference.exists():
            reference.symlink_to(os.path.relpath(source, geom))
    plan = dict(plan, residual_cap_m=CAP_M, cap_status="owner approved 25 mm",
                registered_cases=list(cases), lane=args.lane)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if args.lane == "interventions":
        offsets = {"mean": None, "x_plus2": [.002, 0.], "x_minus2": [-.002, 0.],
                   "y_plus2": [0., .002], "y_minus2": [0., -.002]}
        for case in cases:
            if not (geom / case / "intervention_root.json").is_file():
                raise RuntimeError("No registered reached state for " + case)
            for name, offset in offsets.items():
                run_episode(out, plan, entries[case], "b_" + name, args.model_dir / "mlp512.npz",
                            CAP_M, geom / case, offset)
    else:
        models = ("mlp512", "motor", "linear8", "fixed_bias", "mlp64", "mlp128")
        if args.lane == "refined":
            models = ("mlp512",)
        for method in models:
            checkpoint = None if method == "motor" else args.model_dir / (method + ".npz")
            for case in cases:
                run_episode(out, plan, entries[case], method, checkpoint, CAP_M if checkpoint else None)


if __name__ == "__main__":
    main()
