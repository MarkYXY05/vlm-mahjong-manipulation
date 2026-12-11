from pathlib import Path
import json,sys
p=Path(sys.argv[1]);scratch=Path(sys.argv[2]);kind=sys.argv[3];values=json.loads(sys.argv[4]);ids=json.loads((scratch/(kind+'.json')).read_text());assert len(values)==len(ids)
for token,v in zip(ids,values):
    f=p/'inbox'/token/'response.json'
    if v is None:continue
    ans=(dict(visible=False) if v==False else dict(visible=True,u=v[0],v=v[1])) if kind!='semantic' else dict(phase=v[0],prompt=v[1],evidence=v[2])
    if f.exists():assert json.loads(f.read_text())==ans;continue
    t=f.with_suffix('.new');t.write_text(json.dumps(ans)+'\n');t.rename(f)
