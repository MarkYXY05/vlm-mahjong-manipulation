"""Consume remaining disjoint jobs from the opposite end after source generation releases workers."""
import json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from layouts import P
cases=json.loads((P/"protocol.json").read_text())["families"]
while not all((P/"families"/e["family"]/"source.json").exists() for e in cases):time.sleep(5)
jobs=[]
for e in reversed(cases):
    folder=P/"families"/e["family"];s=json.loads((folder/"source.json").read_text())
    for stage in s["roots"]:
        if not (folder/stage/"controlled/c3/result.json").is_file():jobs.append((e["family"],stage))
def visit(job):
    family,stage=job
    if (P/"families"/family/stage/"controlled/c3/result.json").is_file():return
    with (P/"logs"/f"extra-{family}-{stage}.log").open("a") as log:
        rc=subprocess.run([sys.executable,str(P/"method/branches.py"),family,stage],stdout=log,stderr=subprocess.STDOUT).returncode
    if rc:print(family,stage,rc,flush=True)
with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(visit,jobs))
