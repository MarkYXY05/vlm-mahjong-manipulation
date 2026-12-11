from eligibility import eligible_roots
"""Keep completed roots immutable and parallelize independent simulation processes."""
from pathlib import Path
import os,subprocess,json,time,sys
p=Path(sys.argv[1]);method=p/'method';exe=sys.executable
def read(f):return json.loads(f.read_text())
running={};failed=set();(p/'logs').mkdir(exist_ok=True)
def go(key,args):
    log=(p/'logs'/('job-'+'_'.join(key)+'.log')).open('a')
    pr=subprocess.Popen([exe,'-u',str(method/args[0]),str(p)]+args[1:],stdout=log,stderr=subprocess.STDOUT)
    log.close();running[key]=pr
while True:
    for k,pr in list(running.items()):
        code=pr.poll()
        if code is not None:
            del running[k]
            if code:failed.add(k);print('TECHNICAL',k,code,flush=True)
    external=set()
    owned={v.pid for v in running.values()}
    for cmdf in Path('/proc').glob('[0-9]*/cmdline'):
        if int(cmdf.parent.name) in owned:continue
        try:a=cmdf.read_bytes().rstrip(b'\0').decode().split('\0')
        except (OSError,UnicodeError):continue
        if str(p) not in a:continue
        at=a.index(str(p))
        if at<1:continue
        if a[at-1]==str(method/'source_vlm.py') and len(a)>at+1:external.add(('source',a[at+1]))
        if a[at-1]==str(method/'collect_b.py') and len(a)>at+2:external.add(('branch',a[at+1],a[at+2]))
    es=read(p/'protocol.json')['families'];left=[];available=[]
    for e in es:
        fam=e['family'];d=p/'families'/fam
        f=d/'source.json'
        if not f.exists():
            k=('source',fam)
            if k not in running and k not in failed and k not in external:
                cache=p/'sealed_points'/fam/'request.json'
                if cache.is_file() and (p/'inbox'/read(cache)['id']/'response.json').is_file():available.append((k,['source_vlm.py',fam]))
            left.append(k);continue
        for w in eligible_roots(read(f)):
            if (d/w/'c3'/'result.json').is_file():continue
            k=('branch',fam,w);left.append(k)
            if k not in running and k not in failed and k not in external:available.append((k,['collect_b.py',fam,w]))
    for kind,maxn in [('branch',5),('source',8)]:
        free=maxn-sum(k[0]==kind for k in set(running)|external)
        for k,args in [v for v in available if v[0][0]==kind][:max(0,free)]:go(k,args)
    if not left:break
    time.sleep(2)
