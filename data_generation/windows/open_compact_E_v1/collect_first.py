"""Collect the prespecified first-side natural K4, independently of second-side outcomes."""
import json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from layouts import P
from first_side import prepare
def job(e):
    case=e["family"];f=P/"families"/case
    while not (f/"source.json").exists():time.sleep(2)
    with (P/"logs"/f"first-{case}.log").open("a") as log:
        rc=subprocess.run([sys.executable,str(P/"method/first_side.py"),case],stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:return [dict(family=case,technical_failure=rc)]
        roots=json.loads((f/"source_first.json").read_text())["roots"];rows=[]
        for key in ("open_left","close_left"):
            if key not in roots:rows.append(dict(family=case,stage=key,unreached=True));continue
            rc=subprocess.run([sys.executable,str(P/"method/branches.py"),case,key],stdout=log,stderr=subprocess.STDOUT).returncode
            rows.append(dict(family=case,stage=key,returncode=rc))
        return rows
cases=json.loads((P/"protocol.json").read_text())["families"]
with ThreadPoolExecutor(max_workers=5) as pool:rows=[r for batch in pool.map(job,cases) for r in batch]
(P/"collection_first.json").write_text(json.dumps(rows,indent=2)+"\n")
