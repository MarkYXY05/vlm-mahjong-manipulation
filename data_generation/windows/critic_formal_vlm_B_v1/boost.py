"""Use free workstation capacity to process reached roots in a second lane."""
import sys,time,subprocess,json,os
from pathlib import Path
from eligibility import eligible_roots
p=Path(sys.argv[1]);f=p/'method/collect_b.py';jobs={};failed=set()
while not (p/'all_verified.done').exists():
    for key,v in list(jobs.items()):
        code=v.poll()
        if code is not None:
            if code:failed.add(key);print('technical',key,code,flush=True)
            del jobs[key]
    avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1024**2
    # Leave >=7 GiB free for a burst of source processes and the frozen model.
    if len(jobs)<12 and avail>8.5 and os.getloadavg()[0]<19:
        existing=set()
        for q in Path('/proc').glob('[0-9]*/cmdline'):
            try:a=q.read_bytes().decode(errors='replace').rstrip('\0').split('\0')
            except OSError:continue
            if len(a)>3 and a[-4:-2]==[str(f),str(p)]:existing.add(tuple(a[-2:]))
        found=False
        for folder in sorted((p/'families').iterdir(),reverse=True):
            if not (folder/'source.json').is_file():continue
            for w in eligible_roots(json.loads((folder/'source.json').read_text())):
                k=(folder.name,w);g=folder/w
                if k in existing or k in failed or (g/'c3/result.json').is_file() or list(g.glob('.pending*')):continue
                if (p/'logs'/('job-branch_'+'_'.join(k)+'.log')).exists():continue
                log=(p/'logs'/('boost-'+'-'.join(k)+'.log')).open('a')
                jobs[k]=subprocess.Popen([sys.executable,'-u',str(f),str(p),*k],stdout=log,stderr=subprocess.STDOUT);log.close();found=True;break
            if found:break
    time.sleep(3)
