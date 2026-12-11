"""Publish disjoint physical source families and exact snapshot used for the final models."""
import csv,json,os
from collections import Counter,defaultdict
from pathlib import Path
from data import BASES,records,read,dump,load_arrays,augmentations
def main():
    j=BASES['J'];p=j/'sources.jsonl';old=[json.loads(l) for l in p.read_text().splitlines()]
    out=[r for r in old if r.get('batch_id')=='open_compact_E_v1']
    ep=read(j/'markerless_f/registry.json')['cases'];seed_owner={e['family_id']:e.get('canonical_family',e['family_id']) for e in ep}
    repo='https://github.com/MarkYXY05/libero-mahjong-steering';mainbase=repo+'/tree/windows-working-branch/Project/outputs/libero_mahjong_v1/'
    paths={k:BASES[k].name for k in ('A','B','D','C','E')};paths['G']='two_slot_right_entry_v1';paths['F']=j.name+'/markerless_f'
    train=records('train',['B','D','A','G','En','F']);val=records('validation',['B','G','En','F'])
    assert not {r['family_id'] for r in train}&{r['family_id'] for r in val}
    allrows=train+val+records('validation',['D','C'])+records('train',['Ec'])
    for split in ('train','validation'):
        for b in ('A','B','C','D','F','G'):
            if b=='C' and split=='train' or b=='A' and split=='validation':continue
            rows=[r for r in allrows if r['batch']==b and r['split']==split]
            if not rows:continue
            f='compact/'+split+'.json'
            if b=='G':f='data/'+('cumulative_native_train.json' if split=='train' else 'validation.json')
            families=sorted({r['family_id'] for r in rows});source=repo+'/tree/018f389d47b2cbfbf1e9d6dc072f6911d1b526b7/Project/outputs/libero_mahjong_v1/'+paths[b] if b=='G' else mainbase+paths[b]
            out.append(dict(batch_id=paths[b],shard=b+'-'+split,machine='Google VM (Mac session)' if b=='G' else 'Windows 4090 WSL2',split=split,source_kind='frozen_pi05_libero',
                family_ids=families,asset_version={'A':'marked A','B':'formal B VLM','D':'natural contact D','C':'held-out natural C','G':'native two-slot v2 markerless','F':'markerless five-tile F, face/obstacle variants'}.get(b),
                label_version=rows[0]['label_version'],manifest=paths[b]+'/'+f,package=source,independent_families=len(families),k4_groups=len(rows),candidates=4*len(rows),eligible_for_fit=split=='train',
                development_selection=split=='validation' and b in ('B','G','F')))
    c=augmentations();out.append(dict(batch_id=paths['C'],shard='C-controlled-train',machine='Windows 4090 WSL2',split='train',source_kind='controlled on B natural c0',parent_roots=sorted(c),family_ids=sorted({r['family_id'] for r in train if r['uid'] in c}),k4_groups=len(c),candidates=4*len(c),eligible_for_fit=True,manifest=paths['C']+'/training_groups.json',package=mainbase+paths['C'],asset_version='B from exact parents',label_version='C-2s-protected-fall'))
    numbered_file=j/'mac_audit/numbered_recovered.json'
    if numbered_file.is_file():
        numbered=read(numbered_file)
        out.append(dict(batch_id='multistage_vm_nov29',shard='numbered-reset-and-live-review',
            machine='Google VM (Mac session)',split='development',source_kind='planning_only',
            stage='reset, open, pick',family_ids=sorted({v['family'] for v in numbered['reset_records']}),
            asset_version='Mac numbered multistage Nov29',label_version='planning and remote completion log only',
            package=repo+'/tree/'+numbered['source_commit']+'/Project/outputs/libero_mahjong_v1/multistage_vm_nov29',
            manifest='mac_audit/numbered_recovered.json',independent_families=numbered['independent_tables'],
            reset_plans=numbered['registered_orders'],k4_groups=0,candidates=0,eligible_for_fit=False))
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
    recs=[]
    for r in allrows:
        if r['batch']=='G':base=BASES['MACOUT']
        elif r['batch']=='F':base=j/'markerless_f'
        else:base=BASES[r['batch'][0]]
        recs.append(dict(batch=r['batch'],stage=r['stage_tag'],split=r['split'],family=r['family_id'],root=r['root_id'],
            role='joint_fit' if r in train or r['batch']=='Ec' else ('joint_epoch_selection' if r in val else 'historical_comparison'),
            archive=(('' if r['batch']=='G' else paths[r['batch'][0]]+'/')+str(Path(r['path']).relative_to(base))),candidate_seeds=r['candidate_seeds'],label_version=r['label_version']))
    dump(j/'merged_manifest.json',dict(records=recs,c_control_parents=sorted(c),same_seed_family_link=seed_owner,natural_train_roots=len(train),
        development_selection_roots=len(val),primary_history_holdout={'D':36,'C':16},train_and_validation_family_intersection=[]))
    table=[]
    for batch,split,stage in sorted({(r['batch'],r['split'],r['stage_tag']) for r in allrows}):
        rows=[r for r in allrows if (r['batch'],r['split'],r['stage_tag'])==(batch,split,stage)];coverage=Counter()
        for r in rows:
            a=load_arrays(r['path']);coverage['progress']+=int(a['progress_valid'].sum())
            if 'condition_known' in a:
                known=a['condition_known']&a['predicate_active'][None]
                for k,name in enumerate(('upright','keep_position','keep_order','keep_seated','return')):coverage[name]+=int(known[:,:,k].sum())
            else:coverage['upright']+=4*int(a['active_mask'].sum())
        table.append(dict(batch=batch,split=split,stage=stage,roots=len(rows),families=len({r['family_id'] for r in rows}),**{k:coverage[k] for k in ('progress','upright','keep_position','keep_order','keep_seated','return')}))
    with (j/'supervision.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0],lineterminator='\n');w.writeheader();w.writerows(table)
if __name__=='__main__':main()
