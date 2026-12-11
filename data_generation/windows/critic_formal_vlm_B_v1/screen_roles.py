"""Keep root inputs with unresolved or mis-associated object identity out of strict trainer manifests."""
from pathlib import Path
import json,sys
p=Path(sys.argv[1])/'compact';audit=json.loads((p/'tracking_audit.json').read_text())
valid={r['root'] for r in audit if r['initial_roles_accurate']};bad=[r for r in audit if not r['initial_roles_accurate']]
for split in ('train','validation'):
    f=p/(split+'.json');v=json.loads(f.read_text());v['records']=[r for r in v['records'] if r['root_id'] in valid];f.write_text(json.dumps(v,indent=2)+'\n')
(p/'role_exclusions.json').write_text(json.dumps(bad,indent=2)+'\n')
print('excluded',len(bad),'diagnostics; kept all original branches and compact evidence')
