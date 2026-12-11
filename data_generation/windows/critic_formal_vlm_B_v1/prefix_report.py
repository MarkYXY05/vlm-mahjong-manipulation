from pathlib import Path
import json,sys,collections
import numpy as np
p=Path(sys.argv[1]);fin=p/'candidate_index.jsonl';rows=[];counts=collections.Counter()
for line in fin.read_text().splitlines():
    row=json.loads(line);d=(p/row['result']).parent;r=json.loads((d/'result.json').read_text());n=r['first_candidate_steps']
    with np.load(d/'actions.npz') as x:
        if n:np.testing.assert_array_equal(x['proposed'][:n],x['chunks'][0,:n])
        unchanged=(x['applied'][:n]==x['proposed'][:n]).all(1);xy_changed=~unchanged
        assert np.array_equal(x['applied'][:n,2:],x['proposed'][:n,2:])
        ct=int(unchanged.sum())
    flag=n==5 and ct==5
    info=dict(case=row['case'],window=row['stage'],candidate=row['candidate'],actual_first_steps=n,unchanged_7d_steps=ct,xy_projected_steps=int(xy_changed.sum()),raw_full_five=flag,
        projection_positions=np.flatnonzero(xy_changed).tolist(),short_reason=r['short_reason'],semantic_switch_at_control=r['semantic_switch_step'],two_second_label_observed='40'in r['labels'])
    rows.append(info);counts['consumed_all_five']+=n==5;counts['literal_raw_five']+=flag;counts['short']+=n<5;counts['some_xy_projected']+=ct<n
(p/'prefix_audit.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));(p/'prefix_counts.json').write_text(json.dumps(counts,indent=2)+'\n')
