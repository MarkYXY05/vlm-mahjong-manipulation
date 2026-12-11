"""Human-readable task specifications and measured stage targets for each real shared state."""
import csv,json,os
from collections import Counter
from pathlib import Path
from scenes_f import DATA,read,write
KINDS=dict(open='positive aperture deficit reduction',close='sum of positive excess side clearances reduced',pick='pad midpoint to grasp reference distance reduced',
    transport='incoming-to-goal 3D distance reduced',insert='incoming-to-goal 3D distance reduced',withdraw='pad height and opening shortfall reduced',
    bypass='pad distance to issued route waypoint reduced',park='blocker distance to issued legal buffer reduced',**{'return':'blocker distance to registered origin reduced'})
def main():
    out=[]
    for e in read(DATA/'registry.json')['cases']:
        ep=DATA/'episodes'/e['case_id']
        for f in sorted(ep.glob('roots/*/root.json')):
            v=read(f);c=v['choice'];stage=v['stage'];rows=[read(f.parent/f'c{k}/result.json') for k in range(4)]
            out.append(dict(root=e['case_id']+'-r'+f.parent.name,family=e.get('canonical_family',e['family_id']),split=e['split'],case=e['case_id'],frame=v['frame'],stage_at_root=stage,
                progress_kind=KINDS[stage],unit='m',window='to first confirmed handoff or step 40',target=c.get('target'),method=c.get('method'),pair=c.get('pair'),
                contact_uv=c.get('contact'),arrow_uv=c.get('arrow'),stop_uv=c.get('stop'),permitted=c.get('permitted'),upright=c.get('upright'),at_contact=v['at_contact'],
                known_stage_progress=sum(z['labels']['40']['progress_valid'] for z in rows),rewarded_new_stage=sum(z['labels']['40']['new_stage_reached'] for z in rows),root_file=f.relative_to(DATA).as_posix()))
    with (DATA/'root_metadata.csv').open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
if __name__=='__main__':main()
