"""Count realized scene cells and contact opportunities, with paired outcomes kept within roots."""
import json,sys
from collections import Counter,defaultdict
from pathlib import Path
from withdrawal_roots import put_json
p=Path(sys.argv[1]);es=json.load(open(p/'protocol.json'))['families'];src={e['family']:e for e in es};rows=json.load(open(p/'candidate_audit.json'));groups=json.load(open(p/'root_audit.json'))
roles={k:Counter() for k in ['incoming','left','right','background']};present=sorted({r['family'] for r in rows});cells=defaultdict(list)
for family in present:
    e=src[family]
    for i,face in enumerate(e['faces']):roles[['incoming','left','right'][i] if i<3 else 'background'][face]+=1
    cells[(e['task'],e['gap_mm'],e['background_count'])].append(family)
out=[]
for (task,g,b),fam in sorted(cells.items()):
    rr=[r for r in rows if r['family'] in fam];gg=[v for v in groups if v['family'] in fam and v['control_steps']==40]
    out.append(dict(task=task,gap_mm=g,background=b,families=fam,branches=len(rr),useful=sum(v['useful'] for v in gg),
      protected_fall=sum(v['risk'] for v in gg),mixed_roots=sum(v['mixed'] for v in gg),successful=sum(v['success'] for v in gg),
      background_fall_branches=sum(any(r['labels']['40']['fall_per_object'][3:]) for r in rr),any_robot_or_incoming_neighbor_contact=sum(r['near_neighbor_contact_2s'] for r in rr)))
put_json(p/'diversity_audit.json',dict(scene_cells=out,requested_cells=18,observed_cells=len(cells),faces_per_role={k:dict(v) for k,v in roles.items()}))
