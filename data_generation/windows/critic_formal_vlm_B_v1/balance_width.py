"""Break width-background confounding in unseen prospective single-geometry groups."""
from pathlib import Path
import collections,json,sys,os
import numpy as np
p=Path(sys.argv[1]);manifest=p/'protocol.json';plan=json.loads(manifest.read_text());es=plan['families'];assert not (p/'width_amendment.json').exists()
rng=np.random.default_rng(913822);strata=collections.defaultdict(list)
for e in es:
    num=int(e['family_id'][1:]);basic=not e.get('retry')
    if not basic or num<41 or 121<=num<=160:continue
    cohort='validation' if num>200 else ('representative' if num<=120 else 'withdraw')
    strata[(cohort,e['task'],e['background_count'])].append(e)
updates=[]
for key,group in sorted(strata.items()):
    tally=collections.Counter({w:0 for w in (52,66,80)})
    unset=[]
    for e in group:
        if (p/'families'/e['family']).exists():tally[e['gap_mm']]+=1
        else:unset.append(e)
    rng.shuffle(unset)
    for e in unset:
        widths=[w for w,n in tally.items() if n==min(tally.values())]
        w=int(rng.choice(widths));tally[w]+=1
        if w==e['gap_mm']:continue
        old=e['family'];new=old+'-w2';assert not (p/'families'/old).exists()
        updates.append(dict(original=old,replacement=new,original_width=e['gap_mm'],registered_width=w));e.update(family=new,gap_mm=w)
assert not {v['original'] for v in updates}&{e['family'] for e in es}
val=[e for e in es if e['split']=='validation' and not e.get('retry')]
assert len(set((e['task'],e['gap_mm'],e['background_count']) for e in val))==18
receipt=dict(seed=913822,unseen_source_only=True,pre_replacement_validation_cells=10,post_replacement_validation_cells=18,unchanged_started_validation_case='B201-near',updates=updates,
        reason='Initial single-geometry width and zone reused the same permutation coordinate. Balance widths within task/background count before those sources run. Keep matched geometries, deliberate narrow stratum, splits, role faces, windows and horizon budgets. Fresh visual review for each changed rendered scene.')
(p/'width_amendment.json').write_text(json.dumps(receipt,indent=2)+'\n');tmp=manifest.with_suffix('.amend');tmp.write_text(json.dumps(plan,indent=2)+'\n');os.replace(tmp,manifest)
(p/'width.queue').write_text(''.join(v['replacement']+'\n' for v in updates));print('fresh scenes',len(updates))
