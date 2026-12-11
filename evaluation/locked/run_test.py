"""Run the registered test orders on this workstation. Existing terminal records are immutable."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from observer import call, reuse_answer
from placement_score import placement_success
from token_costs import write_order_cost
from work_orders import instruction

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"
CASES=json.loads((HERE/"protocol/locked.json").read_text())["test"]
MANIFEST={r["case_id"]:r for r in map(json.loads,(HERE.parents[1]/"evaluation/test.jsonl").read_text().splitlines()) if r["tier"]=="primary"}


def read(path):
    return json.loads(path.read_text())


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2)+"\n")


def completed(arm,case):
    for root in (HERE/"completed",RUNS):
        path=root/arm/case/"physical/result.json"
        if path.is_file():return path
        if root==HERE/"completed" and (path.parent.parent/"result.json").is_file():
            return path.parent.parent/"result.json"
    return None


def respond(packet,archive,arm,case,index,key):
    fingerprint=hashlib.blake2b(json.dumps(packet,sort_keys=True,separators=(",",":")).encode(),digest_size=20).hexdigest()
    cache=RUNS/"responses"/case/(("reset" if index==0 else arm)+f"-{index}-{fingerprint}.json")
    sources=[]
    if index==0:sources=[HERE/"shared_reset"/case/"answer.json",cache]
    elif arm in ("B","C"):sources=[cache.with_name(("C" if arm=="B" else "B")+f"-{index}-{fingerprint}.json")]
    for ref in sources:
        if ref.is_file():
            original=read(ref)
            if original["input_id"]==fingerprint:
                return reuse_answer(packet,archive,original.get("answer"),original["receipt"],original["source"],index)
            if index==0:raise ValueError("Registered initial observation differs")
    result=call(packet,key,archive,instruction(MANIFEST[case]["instruction"]))
    if "answer" in result or result.get("error","").startswith("invalid_response_"):
        save(cache,dict(input_id=fingerprint,source=arm,**result))
    return result


def run(arm,case,key):
    if completed(arm,case):return
    dst=RUNS/arm/case
    if dst.exists():
        previous=RUNS/"interruptions"/arm/(case+"-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        previous.parent.mkdir(parents=True,exist_ok=True)
        dst.rename(previous)
    dst.mkdir(parents=True)
    physical=dst/"physical"
    cmd=[str(HERE/"simulation"),"-u","formal_run.py","--case",case,"--arm","B" if arm=="D" else arm,"--out",str(physical)]
    if arm=="D":cmd.append("--transport-help")
    # The frozen runner writes <out>/<case>. Give it a separate parent.
    cmd[cmd.index("--out")+1]=str(dst/"sim")
    env=os.environ.copy()
    env.pop("OPENAI_API_KEY",None)
    start=monotonic()
    with (dst/"execution.log").open("w") as log:
        p=subprocess.Popen(cmd,cwd=HERE,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
        count=0
        try:
            for line in p.stdout:
                if not line.startswith("VLM_PACKET "):
                    log.write(line)
                    continue
                if arm in ("A","A-FT") or count>=9:raise RuntimeError("Observer outside protocol")
                packet=json.loads(line[len("VLM_PACKET "):])
                answer=respond(packet,dst/f"api_{count:02d}",arm,case,count,key)
                p.stdin.write(json.dumps(answer)+"\n");p.stdin.flush()
                count+=1
        finally:
            p.stdin.close();p.stdout.close()
            rc=p.wait()
            write_order_cost(dst)
    folder=dst/"sim"/case
    if (folder/"result.json").is_file():folder.rename(physical)
    save(dst/"process.json",dict(returncode=rc,launcher_elapsed_s=monotonic()-start))
    if rc or not (physical/"result.json").exists():raise RuntimeError(f"Inspect {dst}/execution.log")


def summary():
    rows=[]
    for case in CASES:
        for arm in ("A","A-FT","B","C","D"):
            p=completed(arm,case)
            r=read(p) if p else {}
            technical=r.get("technical")
            f=r.get("measured",{}).get("final",{})
            rows.append(dict(case=case,arm=arm,status=("technical" if technical else "completed") if p else "pending",
                             stable_insertion=f.get("stable_insertion_ever") if not technical else None,
                             complete_order=placement_success(f,MANIFEST[case]["box"]=="return") if p and not technical else None,
                             reason=technical or r.get("termination"),seconds=r.get("wall_seconds"),
                             video=str((p.parent/"dual.mp4").relative_to(HERE)) if p else None))
    RUNS.mkdir(exist_ok=True)
    with (RUNS/"results.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for arm in ("A","A-FT","B","C","D"):
        done=[r for r in rows if r["arm"]==arm and r["status"]=="completed"]
        print(f"{arm}: {len(done)}/15 completed, {sum(r['complete_order'] for r in done)} full orders")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--summary",action="store_true")
    parser.add_argument("--arms",nargs="+",choices=["A", "A-FT", "B", "C", "D"],default=list("ABCD"))
    parser.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    args=parser.parse_args()
    if not args.summary:
        key=os.environ.get("OPENAI_API_KEY")
        if any(a not in ("A","A-FT") for a in args.arms) and not key:parser.error("Export OPENAI_API_KEY for B/C/D")
        for case in args.cases:
            for arm in args.arms:
                if completed(arm,case):continue
                print("Running",case,arm,flush=True)
                run(arm,case,key)
                summary()
    else:summary()
