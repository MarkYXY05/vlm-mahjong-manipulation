"""Load one causal K=4 group and its separately masked supervision."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SPLITS=('train','development','validation','test')
PREDICATES=('upright','keep_position','keep_order','keep_completed_state','return_to_origin')
CAUSAL={'scene_rgb','object_rgb','proprio','goal','roles','object_valid','active_mask','object_features','object_visible',
        'actions','goal_context','slot_anchor_mask','f_goal_cue','f_held','move_permitted','predicate_active'}
SIDE_INPUTS={'goal_valid','object_visible','target_object_mask','target_object_valid','allowed_move','allowed_move_known',
             'vlm_contact_xy','vlm_contact_valid','vlm_direction_xy','vlm_direction_valid','vlm_view','target_parameters','target_parameters_valid'}

def records(split):
    if split not in SPLITS:raise ValueError(split)
    with (ROOT/'training_data/native_critic/manifests'/(split+'.jsonl')).open() as stream:
        for line in stream:yield json.loads(line)

def load(row):
    with np.load(ROOT/row['object'],allow_pickle=False) as z:
        inputs={k:z[k] for k in CAUSAL.intersection(z.files)}
        y={k:z[k] for k in ('progress','progress_valid','useful','violation')}
        n=len(inputs['roles'])
        labels=np.zeros((4,n,len(PREDICATES)),bool)
        known=np.zeros_like(labels)
        if 'condition_events' in z:
            labels=z['condition_events']
            known=z['condition_known'] & z['predicate_active'][None]
        else:
            labels[:,:,0]=y['violation']
            known[:,:,0]=inputs['active_mask']
    if row.get('joint_labels'):
        with np.load(ROOT/row['joint_labels'],allow_pickle=False) as z:
            mapping=[0,1,2,4,3]  # Mac uses return-to-place before keep-completed-state.
            inputs.update({k:z[k] for k in SIDE_INPUTS})
            inputs['predicate_active']=z['predicate_active'][:,mapping]
            labels=z['predicate_event'][:,:,mapping]
            known=z['predicate_known'][:,:,mapping] & inputs['predicate_active'][None]
            for endpoint in ('native','2s','first'):
                for label in ('progress','useful'):
                    for suffix in ('','_valid'):
                        key=f'{label}_{endpoint}{suffix}';y[key]=z[key]
    y.update(events=labels,known=known)
    return inputs,y

def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=SPLITS);p.add_argument('--uid');args=p.parse_args()
    if args.uid:
        row=next((r for r in records(args.split) if r['uid']==args.uid),None)
        if not row:p.error('UID absent from this split')
        x,y=load(row)
        print(json.dumps(dict(uid=row['uid'],domain=row['label_domain'],inputs={k:list(v.shape) for k,v in x.items()},known_labels=int(y['known'].sum())),indent=2))
    else:
        rows=list(records(args.split))
        print(json.dumps(dict(split=args.split,groups=len(rows),families=len({r['family_group'] for r in rows}),batches=dict(collections.Counter(r['batch'] for r in rows))),indent=2))
if __name__=='__main__':main()
