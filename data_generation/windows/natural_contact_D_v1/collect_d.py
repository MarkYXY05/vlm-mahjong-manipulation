"""Collect natural K=4 once a registered fully visual source is sealed."""
import json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from eligibility import eligible_roots

p=Path(os.environ["PYC"]); b=Path(os.environ["FORMAL_B"]);cfg=json.loads((p/"protocol.json").read_text())
cases=set(e["family"] for e in cfg["families"]);futures=[];status=[]
def collect(case,stage):
    target=p/"logs"/f"natural-{case}-{stage}.log"
    with target.open("a") as log:
        command=[sys.executable,str(p/"method/branches_d.py"),str(p),case,stage]
        rc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
    return dict(case=case,stage=stage,returncode=rc)
with ThreadPoolExecutor(max_workers=6) as pool:
    while cases:
        for case in sorted(cases.copy()):
            f=p/"families"/case/"source.json"
            if not f.exists():continue
            try:source=json.loads(f.read_text())
            except json.JSONDecodeError:continue
            eligible=eligible_roots(source)
            for stage in ("entry","semantic","contact"):
                if stage in eligible:futures.append(pool.submit(collect,case,stage))
                else:status.append(dict(case=case,stage=stage,not_reached_or_previously_terminal=True,source_reason=source["reason"]))
            cases.remove(case)
        if cases:time.sleep(3)
    status.extend(future.result() for future in futures)
(p/"collection.json").write_text(json.dumps(status,indent=2)+"\n")
