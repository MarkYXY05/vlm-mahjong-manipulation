"""Version-aware native K=4 data. Conditions without supervision are masked."""
import json, os, zlib
from functools import lru_cache
from pathlib import Path
from collections import Counter
import numpy as np
import torch

STAGES=("open","pick","transport","insert","withdraw","close","bypass","park","return")
PRED=("upright","keep_position","keep_order","keep_seated","return_to_origin")
ROLE=3+2+len(PRED)+1
GOAL=8+len(STAGES)+10+2+8
BASES={k:Path(os.environ[k]) for k in ("A","B","C","D","E","J","PP","R","MACOUT")}
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(".part"+p.suffix)
    q.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+"\n");q.replace(p)
def stage_of(r):
    s=r.get('stage','insert')
    if s in ("entry","contact","semantic","hover"):return "withdraw" if r.get("semantic_phase")=="withdraw" else ("transport" if s=="hover" else "insert")
    return s
def records(split,batches):
    root = Path(os.environ['ORGANIZED_ROOT'])
    manifest = root / 'training_data/native_critic/manifests' / (split + '.jsonl')
    allowed = ('joint_fit', 'joint_fit_overlay') if split == 'train' else ('joint_epoch_selection',)
    with manifest.open() as stream:
        by_id = {r['uid']: r for r in map(json.loads, stream)}
    recipe = manifest.parent.parent / 'recipes/source_order.jsonl'
    selected = []
    with recipe.open() as stream:
        for entry in map(json.loads, stream):
            batch = entry['batch']
            if entry['split'] != split or batch not in batches:
                continue
            if entry['use'] not in allowed and (split != 'validation' or batch not in ('C', 'D')):
                continue
            row = by_id[entry['uid']]
            selected.append(dict(row, path=str(root / row['object']),
                                 family_id=entry['family_id'], stage_tag=entry['stage']))
    if 'Cc' in batches:
        for row in by_id.values():
            if row['batch'] == 'Cc':
                selected.append(dict(row, path=str(root / row['object']),
                                     family_id=row['family'], stage_tag=stage_of(row)))
    return selected

@lru_cache(maxsize=None)
def load_arrays(file):
    with np.load(file,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def augmentations():
    result = {}
    for row in records('train', ['Cc']):
        data = load_arrays(row['path'])
        result[row['parent_root']] = {k: data[k] for k in ('actions', 'progress', 'useful', 'violation')}
    return result

def goal_role(arr,stage,batch,joint):
    old=np.asarray(arr['goal']); mac='goal_context' in arr
    if batch=='A':old=np.r_[old,1.,0.,0.,0.]
    if not joint:
        if mac:
            ctx=arr['goal_context'];xy=ctx[:2]+arr['proprio'][-1,:2] if ctx[5] else np.zeros(2)
            goal=np.r_[1.,0.,xy,stage!='withdraw',stage=='withdraw',0.,0.]
            role=np.zeros_like(arr['roles']);role[0,0]=1;role[1:5,1]=1
            return goal.astype('float32'),role
        return old[:8].astype('float32'),arr['roles'].astype('float32')
    goal=np.zeros(GOAL,np.float32);goal[8+STAGES.index(stage)]=1
    count=len(arr['roles']);role=np.zeros((count,ROLE),np.float32)
    role[:,:3]=arr['roles']
    active=arr['active_mask'];role[:,5]=active
    if mac:
        ctx=arr['goal_context'];goal[8+len(STAGES):8+len(STAGES)+10]=ctx
        goal[:2]=[1,0];goal[2:4]=ctx[:2]+arr['proprio'][-1,:2] if ctx[5] else 0
        goal[4:8]=[stage!='withdraw',stage=='withdraw',0,0]
        role[:,3:5]=arr['slot_anchor_mask']
    else:
        goal[:8]=old[:8];role[1,3]=1;role[2,4]=1
        if goal[1]:role[:,3:5]=0
    if 'f_goal_cue' in arr:
        goal[-10:-8]=arr.get('f_held',np.zeros(2));goal[-8:]=arr['f_goal_cue'];role[:,5:10]=arr['predicate_active'];role[:,-1]=arr['move_permitted']
    elif batch in ("En","Ec"):role[:,-1]=role[:,2]
    return goal,role

def inputs(arr,stage,batch,joint):
    g,roles=goal_role(arr,stage,batch,joint)
    x={k:arr[k] for k in ('scene_rgb','object_rgb','proprio','object_valid','active_mask','actions')}
    x.update(goal=g,roles=roles,object_features=arr['object_visible'] if 'object_visible' in arr else arr['object_features'])
    return x

def sample(r,joint,extra=None):
    arr=load_arrays(r['path']);x=inputs(arr,r['stage_tag'],r['batch'],joint)
    labels=dict(progress=arr['progress'],progress_valid=arr['progress_valid'],useful=arr['useful'],violation=arr['violation'])
    if extra is not None:
        x['actions']=extra['actions'];labels.update({k:extra[k] for k in ('progress','useful','violation')})
    n=len(x['roles']);p=len(PRED) if joint else 1
    mask=np.zeros((4,n,p),bool);events=np.zeros_like(mask);mask[:,:,0]=x['active_mask'];events[:,:,0]=labels['violation']
    if joint and 'condition_known' in arr:
        mask=arr['condition_known']&arr['predicate_active'][None];events=arr['condition_events']
    labels.update(mask=mask,events=events)
    return x,labels

def tensor_inputs(x,device='cuda',prefix=None):
    def tensor(a):return torch.as_tensor(a,device=device).unsqueeze(0)
    tx={k:tensor(a) for k,a in x.items() if k!='scene_rgb' or prefix is None}
    if prefix is not None:tx.update(prefix)
    for k,v in list(tx.items()):
        if k.endswith('_rgb'):tx[k]=v.float()/255.
        elif k not in ('object_valid','active_mask','sig','dino'):tx[k]=v.float()
    return tx

def tensors(r,joint,device='cuda',extra=None,prefix=None,hidden=False):
    x,y=sample(r,joint,extra);tx=tensor_inputs(x,device,prefix)
    def tensor(a):return torch.as_tensor(a,device=device).unsqueeze(0)
    if hidden:
        h=load_arrays(str(BASES['R']/'hidden'/(r['root_id']+'.npz')))['features'];h=np.repeat(h[:1],4,axis=0) if extra else h
        tx['hidden']=tensor(h).float()
    ty={k:tensor(a).to(torch.float32 if k=='progress' else torch.bool) for k,a in y.items()}
    return tx,ty

def check_receipts(rows):
    for r in rows:
        a=load_arrays(r['path'])
        assert np.array_equal(a['noise_seeds'],r['candidate_seeds']) and len(set(r['candidate_seeds']))==4
        if 'archive_receipt' in r:
            buf=Path(r['path']).read_bytes();assert len(buf)==r['archive_receipt']['bytes'] and '%08x'%(zlib.crc32(buf)&0xffffffff)==r['archive_receipt']['crc32']
        assert np.isfinite(a['actions']).all() and a['actions'].shape==(4,5,7)
        assert np.isfinite(a['progress']).all() and not (a['active_mask']&~a['object_valid']).any()
