"""Read every item through the real CPU trainer dataset. No optimizer or training."""
import json,sys
from pathlib import Path
from critic_head import CriticConfig
from critic_fit import BranchDataset,_sensor_contract
p=Path(sys.argv[1]);cfg=CriticConfig(goal_dim=8,object_feature_dim=2);summary={};seen=set()
for split in ('train','validation'):
    data=BranchDataset(p/'compact'/(split+'.json'),cfg)
    _sensor_contract(data.metadata['sensor_contract'])
    fam={r['family_id'] for r in data.records};assert fam.isdisjoint(seen);seen.update(fam)
    for i in range(len(data)):x,y=data[i]
    summary[split]=dict(roots=len(data),families=len(fam),candidates=4*len(data),family_ids=sorted(fam))
(p/'compact'/'reader_check.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
