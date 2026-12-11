"""Run explicit five-step residual interventions, never natural K=4 proposals."""
import argparse
from pathlib import Path

from collect_residual import read, run_episode, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", default=["zero", "geometry"],
                   choices=["zero", "geometry", "mean", "x_plus2", "x_minus2", "y_plus2", "y_minus2"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--residual-cap-m", type=float)
    a = p.parse_args(); plan = read(a.out/"plan.json")
    entries = {e["case_id"]:e for e in plan["entries"]}
    delta = {"x_plus2":[.002,0.], "x_minus2":[-.002,0.],
             "y_plus2":[0.,.002], "y_minus2":[0.,-.002]}
    for case in a.cases:
        entry = entries[case]
        if entry["split"] != "train": raise ValueError("Outcome-refinement interventions are train-only")
        source = a.out/"episodes"/"geometry"/case
        if not (source/"intervention_root.json").exists():
            write(a.out/"intervention_exclusions"/(case+".json"),
                  dict(case_id=case, reason="No reached registered low/precontact query", forced_state=False))
            continue
        for condition in a.conditions:
            model = a.checkpoint if condition not in ("zero", "geometry") else None
            if condition not in ("zero", "geometry") and model is None:
                raise ValueError("Learned intervention requires the frozen imitation model")
            run_episode(a.out, plan, entry, "b_"+condition, model, a.residual_cap_m,
                        source, delta.get(condition))


if __name__ == "__main__": main()
