"""Preserve original zero/geometry logs; correct their replay predecessor metadata.

The old controls never consumed this feature, so actions and physical outcomes
are unchanged. Only the first root tuple's previous pad/time is supplied from
the archived, exactly matched geometric replay. Future collection records it
directly. Learned interventions are never repaired by this script.
"""
import argparse
import json
from pathlib import Path
import zlib


def receipt(path):
    b=path.read_bytes();return dict(bytes=len(b),crc32="%08x"%zlib.crc32(b))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);a=p.parse_args()
    for method in ("b_zero","b_geometry"):
        for f in sorted((a.out/"episodes"/method).glob("*/tuples.jsonl")):
            result=json.loads((f.parent/"outcome.json").read_text())
            rows=[json.loads(x) for x in f.read_text().splitlines()]
            if not rows or rows[0]["previous_pad_world_m"] is not None:continue
            if not result.get("exact_branch_root"):raise ValueError("Root identity was not verified")
            tick=rows[0]["control_tick"]
            if tick<=0:continue
            original=a.out/"episodes/geometry"/f.parent.name/"tuples.jsonl"
            prev=next(r for r in map(json.loads,original.read_text().splitlines()) if r["control_tick"]==tick-1)
            rows[0]["previous_pad_world_m"]=prev["pad_world_m"]
            rows[0]["previous_time_s"]=prev["time_s"]
            dest=f.parent/"tuples_velocity_v2.jsonl"
            body="".join(json.dumps(r,allow_nan=False)+"\n" for r in rows)
            if dest.exists() and dest.read_text()!=body:raise ValueError("Existing correction differs")
            if not dest.exists():dest.write_text(body)
            note=dict(change="First branch tuple predecessor restored from actual matched reset-to-root replay; original tuples retained",
                      original_tuple_receipt=receipt(f),corrected_tuple_receipt=receipt(dest),
                      predecessor_source=str(original.relative_to(a.out)),predecessor_control_tick=tick-1,
                      controls_unchanged=True,physical_outcomes_unchanged=True,learned_action_not_previously_executed=True)
            (f.parent/"velocity_metadata_correction.json").write_text(json.dumps(note,indent=2)+"\n")
            print(str(dest),flush=True)


if __name__=="__main__":main()
