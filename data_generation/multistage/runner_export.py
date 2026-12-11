"""Export completed natural K4 metadata/labels, keeping development and train separate."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):return json.loads(path.read_text())
def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def export(out):
    groups={};sources=[]
    for completed in sorted((out/'roots').glob('*/complete.json')):
        folder=completed.parent;root=read(folder/'root.json');rows=read(completed)
        if len(rows)!=4 or any(not r['complete'] or r['steps']!=40 for r in rows):
            continue
        prior=np.asarray(root['initial_fallen'],bool)
        protection=np.asarray([r['active_mask'] for r in rows],bool)
        active=protection & ~prior[None]
        events=np.asarray([r['new_fall_per_object'] for r in rows],bool)
        # Only upright has a fully specified per-object event in this tranche.
        np.savez_compressed(folder/'labels.npz',progress_m=[r['progress_m'] for r in rows],
            progress_valid=[r['progress_valid'] for r in rows],progress_at_2s_m=[r['progress_at_2s_m'] for r in rows],
            useful=[r['useful'] for r in rows],stage_completed=[r['stage_completed'] for r in rows],
            stage_completion_lost=[r['stage_completion_lost'] for r in rows],
            predicate_names=np.asarray(['upright']),predicate_active=active[:,:,None],
            predicate_event=events[:,:,None],predicate_known=np.ones(events.shape+(1,),bool),
            prior_fallen=prior,protection_role_mask=protection,object_names=root['object_names'])
        relative=folder.relative_to(out).as_posix()
        record=dict(root_id=root['root_id'],episode_id=root['episode_id'],family_id=root['family_id'],
            split=root['split'],stage_at_root=root['stage_at_root'],source_kind='natural_policy',
            inputs=relative+'/critic_inputs.npz',proposals=relative+'/proposals.npz',
            labels=relative+'/labels.npz',metadata=relative+'/root.json',
            candidate_outcomes=relative+'/complete.json',candidate_seeds=root['candidate_seeds'],
            vlm_spec=root['vlm_spec'],k=4,prefix=5,horizon=40,
            label_version='multistage_native_development_v1',
            restoration_method=root['restoration_method'],
            object_crops='not_generated; no simulator-truth crops',
            unscored_conditions=['keep_in_place_without_registered_tolerance'])
        groups.setdefault(root['split'],[]).append(record)
    for split,records in groups.items():
        file=split+'_manifest.json'
        write(out/file,dict(schema='native_multistage_windows_v1',split=split,records=records,
            input_contract='Only inputs/proposals/VLM metadata are predictors; labels and truth task_spec are supervision/evidence.',
            families=len(set(r['family_id'] for r in records)),roots=len(records),candidates=4*len(records)))
        sources.append(dict(machine='gcp-existing-vm',source_family_ids=sorted(set(r['family_id'] for r in records)),
            split=split,asset_version='numbered_free_tiles_40x30x20mm_35g',
            label_version='multistage_native_development_v1',manifest=file,
            package_location='multistage_vm_nov29/',natural_roots=len(records),natural_candidates=len(records)*4))
    (out/'sources.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in sources))
    print(json.dumps({k:dict(roots=len(v),families=len(set(r['family_id'] for r in v))) for k,v in groups.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    export(p.parse_args().out)
