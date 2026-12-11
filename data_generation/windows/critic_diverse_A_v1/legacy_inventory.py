"""Index local stage 3a rows without mixing generator provenance or counting VM videos as raw data."""
import json,sys
from pathlib import Path
from withdrawal_roots import put_json
p,first,second,release=map(Path,sys.argv[1:])
rows=[];roots=[]
for dataset,base,tag in [('release_windows',release,'5f08f7e'),('first_contact',first,'95d1c62'),('contact_continuation',second,'60dd250')]:
    for g in sorted((base/'roots').iterdir()):
        cs=[]
        if not (g/'critic_inputs.npz').exists():raise FileNotFoundError(g/'critic_inputs.npz')
        for i in range(4):
            d=g/('candidate_'+str(i));r=json.load(open(d/'result.json'));assert (d/'physics.npz').is_file() and (d/'actions.npz').is_file()
            full=r['first_candidate_steps']==5 and r['steps']==40
            cs.append(dict(batch=dataset,commit=tag,root=g.name,family=r['layout'],candidate=i,full_first_five=full,
                attribution='actual five-step policy prefix' if full else 'partial prefix plus semantic replan',actual_prefix_steps=r['first_candidate_steps'],
                time_s=2,progress_m=r['progress_m'],per_tile_falls=r['protected_fallen'],new_stable=r['new_stable'],terminal_success=r['complete_at_end']))
        whole=all(x['full_first_five'] for x in cs)
        for x in cs:x['complete_four_candidate_group']=whole
        roots.append(dict(batch=dataset,root=g.name,family=r['layout'],standard_group=whole));rows+=cs
put_json(p/'prior_eligibility.json',dict(rows=rows,roots=roots,vm_additional_outcomes=20,vm_current_handoff='video and outcome evidence; no corresponding full child packets in matched handoff',
    scripted_additional_short_branches=12,scripted_note='old nominal geometry 711, keep source type and evaluation domain distinct. Historical direct long control is not an independent short branch.'))
