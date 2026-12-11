"""Enroll every reached root of the preassigned train/development families, retaining zero-window episodes."""
import os,sys,time,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scenes_f import DATA,read,write

def main():
    cases=read(DATA/'registry.json')['cases'][int(os.environ.get('F_OFFSET','0')):];pending={e['case_id'] for e in cases};tasks=[]
    def collect(case,i):
        d=DATA/'episodes'/case/'roots'/str(i)
        if all((d/f'c{k}/result.json').exists() for k in range(4)):return dict(case=case,root=i,rc=0)
        with (Path(os.environ['R'])/'logs'/f'branches-{case}-{i}.log').open('a') as log:
            proc=subprocess.run([sys.executable,str(Path(__file__).with_name('branches_f.py')),case,str(i)],stdout=log,stderr=subprocess.STDOUT)
        return dict(case=case,root=i,rc=proc.returncode)
    with ThreadPoolExecutor(max_workers=int(os.environ.get('F_BRANCH_WORKERS','7'))) as ex:
        while pending:
            for case in sorted(pending.copy()):
                file=DATA/'episodes'/case/'result.json'
                if file.is_file():
                    r=read(file)
                    for i in range(r['stage_roots']):tasks.append(ex.submit(collect,case,i))
                    pending.remove(case)
            if pending:time.sleep(3)
        complete=[t.result() for t in tasks]
    write(DATA/('collection'+os.environ.get('F_LOG_SUFFIX','')+'.json'),complete)
    if any(r['rc'] for r in complete):raise RuntimeError('see per-root branch exit records')
if __name__=='__main__':main()
