"""Use free simulation workers after the source queue drains. Primary collector retains all receipts."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from eligibility import eligible_roots

def main():
    p=Path(os.environ["NEW_D"])
    es=json.loads((p/"protocol.json").read_text())["families"]
    while sum((p/"families"/e["family"]/"source.json").exists() for e in es)<len(es):
        time.sleep(5)
    def visit(job):
        case,stage=job
        if (p/"families"/case/stage/"c3/result.json").is_file():
            return
        with (p/"logs"/f"extra-{case}-{stage}.log").open("a") as log:
            r=subprocess.run([sys.executable,str(p/"method/branches_d.py"),str(p),case,stage],stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:print("technical failure",case,stage,r.returncode,flush=True)
    # Process reverse order to avoid waiting on the same root as the primary six workers.
    jobs=[(e["family"],w) for e in reversed(es) for w in eligible_roots(json.loads((p/"families"/e["family"]/"source.json").read_text()))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(visit,jobs))
if __name__=="__main__":main()
