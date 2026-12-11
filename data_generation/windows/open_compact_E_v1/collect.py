"""Queue both stages once each source has finished. Preserve failed sources and exact denominators."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,os,sys,subprocess,time
from layouts import P
def job(family,stage):
    with (P/"logs"/f"branch-{family}-{stage}.log").open("a") as log:
        ret=subprocess.run([sys.executable,str(P/"method/branches.py"),family,stage],stdout=log,stderr=subprocess.STDOUT)
    return dict(family=family,stage=stage,returncode=ret.returncode)
cases={e["family"] for e in json.loads((P/"protocol.json").read_text())["families"]};tasks=[];status=[]
with ThreadPoolExecutor(max_workers=int(os.environ.get("ROW_WORKERS","9"))) as pool:
    while cases:
        for family in sorted(cases.copy()):
            f=P/"families"/family/"source.json"
            if not f.exists():continue
            try:s=json.loads(f.read_text())
            except json.JSONDecodeError:continue
            for stage in ("open","close"):
                if stage in s["roots"]:tasks.append(pool.submit(job,family,stage))
                else:status.append(dict(family=family,stage=stage,unreached=s["reason"]))
            cases.remove(family)
        if cases:time.sleep(2)
    status.extend(f.result() for f in tasks)
(P/"collection.json").write_text(json.dumps(status,indent=2)+"\n")
