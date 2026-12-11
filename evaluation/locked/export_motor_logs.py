"""Bundle existing A-FT event and action logs. Uses only the Python standard library."""

import argparse
import csv
import io
import json
from pathlib import Path
import re
import zipfile


EPISODE_FILES = (
    "run.json", "result.json", "primary_score.json", "measured_steps.jsonl",
    "decisions.jsonl", "trajectory.npz", "latency.jsonl",
)


def recorded_events(folder, run, result):
    measured = result.get("measured", {})
    final = measured.get("final", {})
    first = measured.get("events", {})
    row = {
        "case": run["case"],
        "split": run["split"],
        "termination": result.get("termination"),
        "technical": result.get("technical"),
        "motor_steps": result.get("motor_steps"),
        "grasp_frame": first.get("grasped"),
        "lift_frame": first.get("lifted"),
        "transport_frame": first.get("transported"),
        "first_release_flag_frame": None,
        "first_release_flag_height_mm": None,
        "first_release_flag_aperture_mm": None,
        "first_seated_flag_frame": None,
        "stable_frame": first.get("inserted_stable"),
        "transported": final.get("transported"),
        "released": final.get("released"),
        "incoming_ever_fallen": final.get("incoming_ever_fallen"),
        "protected_intact": final.get("protected_intact"),
        "seated_at_end": final.get("seated"),
        "missing_files": " ".join(name for name in EPISODE_FILES if not (folder / name).is_file()),
    }
    trace = folder / "measured_steps.jsonl"
    if trace.is_file():
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                frame = json.loads(line)
                if frame.get("released") and row["first_release_flag_frame"] is None:
                    row["first_release_flag_frame"] = frame["frame"]
                    row["first_release_flag_height_mm"] = frame.get("height_mm")
                    row["first_release_flag_aperture_mm"] = frame.get("aperture_mm")
                if frame.get("seated") and row["first_seated_flag_frame"] is None:
                    row["first_seated_flag_frame"] = frame["frame"]
    return row


def collect(root):
    episodes = {}
    for path in sorted(root.rglob("run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        actor = run.get("actor") or {}
        if actor.get("evaluated_as") != "A-FT" and actor.get("model") != "pi05_mahjong_lora":
            continue
        case = run["case"]
        split = run["split"]
        if split not in ("test", "validation") or not re.fullmatch(rf"org1-{split}-[0-9]+-[ab]", case):
            continue
        if case in episodes:
            raise ValueError(f"Multiple runs for {case}. Select one run directory per checkpoint.")
        result_path = path.with_name("result.json")
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
        episodes[case] = (path.parent, recorded_events(path.parent, run, result))
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Existing A-FT parent directory containing the episode run.json files")
    parser.add_argument("--output", type=Path, default=Path("aft-diagnostics.zip"))
    args = parser.parse_args()
    episodes = collect(args.root)
    if not episodes:
        parser.error("No A-FT run.json files found. Point to the original run folders on the evaluation machine.")
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=next(iter(episodes.values()))[1].keys())
    writer.writeheader()
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED) as bundle:
        for case, (folder, row) in episodes.items():
            writer.writerow(row)
            for name in EPISODE_FILES:
                file = folder / name
                if file.is_file():
                    bundle.write(file, f"{row['split']}/{case}/{name}")
        bundle.writestr("events.csv", csv_text.getvalue())
    print(f"Packed {len(episodes)} A-FT orders into {args.output}. See events.csv for missing fields and files.")


if __name__ == "__main__":
    main()
