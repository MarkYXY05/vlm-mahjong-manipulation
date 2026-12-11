from pathlib import Path
import ast,json,os,sys,time
p=Path(sys.argv[1]);keys=[]
for l in (p/'logs/dispatch.log').read_text().splitlines():
    if l.startswith('TECHNICAL '):
        k=ast.literal_eval(l[len('TECHNICAL '):l.rindex(')')+1])
        if k[0]=='source':keys.append(k[1])
for fam in dict.fromkeys(keys):
    d=p/'families'/fam
    if (d/'source.json').is_file():continue
    active=False
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=f.read_bytes().decode(errors='ignore').rstrip('\0').split('\0')
        except OSError:continue
        if len(a)>2 and a[-3:]==[str(p/'method/source_vlm.py'),str(p),fam]:active=True
    if active:continue
    if d.exists():
        t=p/'technical_interruptions'/fam/('source-'+str(time.time_ns()));t.parent.mkdir(parents=True,exist_ok=True);os.rename(d,t)
    print(fam)
