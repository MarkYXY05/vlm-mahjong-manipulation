"""Export only complete K=4 groups with valid five-step attribution for the repository trainer."""
from pathlib import Path
import json,sys,zlib,collections
import numpy as np
from formal_tracker import track
from eligibility import eligible_roots
from withdrawal_roots import put_json

def read(p):return json.loads(p.read_text())
def run(p):
    es=read(p/'protocol.json')['families'];out=p/'compact';out.mkdir(exist_ok=True);by={'train':[],'validation':[]};diag=[]
    for e in es:
        d=p/'families'/e['family'];f=d/'source.json'
        if not f.is_file():continue
        src=read(f)
        for w,root in eligible_roots(src).items():
            g=d/w;receipts=[g/f'c{i}'/'result.json' for i in range(4)]
            if not all(f.is_file() for f in receipts):continue
            rr=[read(f) for f in receipts];key=e['family']+'-'+w;reason=None
            if any('40' not in r['labels'] for r in rr):reason='two-second horizon censored'
            elif any(r['short_prefix'] for r in rr):reason='semantic interruption inside first five; full candidates retained in per-candidate index'
            if reason:diag.append(dict(root=key,included=False,reason=reason));continue
            item=track(d,src,e,g)
            if item is None:diag.append(dict(root=key,included=False,reason='visual neighbor roles unresolved at reset'));continue
            x,detail=item
            phase=root['semantic']['phase'] if root['routed'] else 'place'
            x['goal']=np.r_[x['goal'],np.array([phase==q for q in ('place','withdraw','manipulate','inspect')],np.float32)].astype(np.float32)
            with np.load(g/'proposals.npz') as z:seeds=z['seeds'].copy();x['actions']=z['chunks'][:,:5].astype(np.float32)
            # Actions are policy proposals, scored conditional on the unchanged deployed XY guide.
            ys=[r['labels']['40'] for r in rr]
            x.update(noise_seeds=seeds,progress=np.asarray([y['progress_m'] for y in ys],np.float32),progress_valid=np.ones(4,bool),violation=np.asarray([y['fall_per_object'][:3] for y in ys],bool),
                     useful=np.asarray([y['progress_m']>=.005 or y['new_stable'] for y in ys],bool))
            archive=out/(key+'.npz');np.savez_compressed(archive,**x);data=archive.read_bytes()
            by[e['split']].append(dict(root_id=key,family_id=e['family_id'],episode_id=e['family'],geometry_id=e['family_id']+'-r'+str(e.get('retry',0)),stage=w,semantic_phase=phase,policy_prompt=root['prompt'],
                object_ids=['incoming','left','right'],archive=archive.name,archive_receipt=dict(bytes=len(data),crc32='%08x'%(zlib.crc32(data)&0xffffffff)),
                source_kind='natural_policy',restore_verified=True,candidate_seeds=seeds.tolist(),observation_end_time_s=root['t_s'],branch_start_time_s=root['t_s']))
            diag.append(dict(root=key,included=True,**detail))
    for split,rows in by.items():
        put_json(out/(split+'.json'),dict(schema='libero_mahjong_critic_v1',split=split,data_kind='real_simulator_branches',k=4,
            generator_id='formal-vlm-xy-semantic-pi05-b01',label_version='native-2s-distance/new-protected-fall-v1',
            sensor_contract=dict(scope='deployable',goal_source='task_spec',object_localization='image_tracker',object_feature_sources=['rgb_estimate','rgb_estimate'],
                                 goal_encoding='registered task one-hot, live visual target XY, and causal placement/withdraw/manipulate/inspect one-hot; raw prompt preserved in the manifest',
                                 object_features='Per-camera natural ceramic top sighting; robot pose and last registered visually estimated neighbor positions determine the fallback crop.'),
            records=rows))
    put_json(out/'tracking.json',diag);print({k:len(v) for k,v in by.items()},collections.Counter(r.get('reason') for r in diag))
if __name__=='__main__':run(Path(sys.argv[1]))
