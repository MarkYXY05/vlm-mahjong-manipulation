"""Seeded, restartable optimizer and development-validation selection for the paired comparisons."""
import argparse,csv,json,math,os,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as TF
from critic_fit import apply_normalizer
from data import BASES,STAGES,augmentations,records,tensors,dump,read,check_receipts
from networks import VisualCritic,HiddenCritic
from prefix_build import read_prefix,file_for

def build_model(arm,joint):
    return HiddenCritic() if arm.startswith("pi_hidden") else VisualCritic(joint,arm.startswith("dual"))
def load_trainable(net,sta,expand=False):
    current=dict(net.named_parameters())
    with torch.no_grad():
        for n,p in current.items():
            if not p.requires_grad:continue
            if n not in sta:
                if expand and n.startswith("other."):continue
                raise KeyError(n)
            w=sta[n]
            if w.shape==p.shape:p.copy_(w)
            elif expand and n in ('roles.weight','goal.weight'):
                p.zero_();p[:,:w.shape[1]].copy_(w)
            else:raise ValueError((n,w.shape,p.shape))
def params(net):return {n:p.detach().cpu() for n,p in net.named_parameters() if p.requires_grad}
def loss(pred,y):
    p,logit=pred
    mse=((p-y['progress']).square()*y['progress_valid']).sum(1)/y['progress_valid'].sum(1).clamp_min(1)
    bce=(TF.binary_cross_entropy_with_logits(logit,y['events'].float(),reduction='none')*y['mask']).sum((-2,-1)).mean(1)
    return (mse+.001*bce).mean()
def family_mean(pairs):
    families=defaultdict(list)
    for f,v in pairs:families[f].append(float(v))
    return float(np.mean([np.mean(v) for v in families.values()]))
def aggregate(scores,stage_balanced):
    groups=defaultdict(list)
    for r,z in scores:groups[r['stage_tag'] if stage_balanced else 'all'].append((r['family_id'],z))
    return float(np.mean([family_mean(v) for v in groups.values()]))
def prefix(r):
    return {k:x.to('cuda') for k,x in read_prefix(str(file_for(r))).items()}
def observe(net,r,joint,big,hidden,norm,extra=None):
    x,y=tensors(r,joint,extra=extra,prefix=prefix(r) if big else None,hidden=hidden)
    with torch.autocast('cuda',torch.bfloat16,enabled=big):
        p=net(apply_normalizer(x,norm))
    return p,y
def batch_plan(train,epochs,joint,expanded):
    rng=torch.Generator().manual_seed(28662)
    if not joint:
        return [torch.randperm(len(train),generator=rng).tolist()[:len(train) if expanded else 319] for _ in range(epochs)]
    groups=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(train):groups[r['stage_tag']][r['family_id']].append(i)
    def perm(x):return [x[j] for j in torch.randperm(len(x),generator=rng).tolist()]
    n=max(320,4*math.ceil(len(train)/4));stages=sorted(groups)
    plans=[]
    for ep in range(epochs):
        walks={s:[] for s in stages}
        for i in range(n):
            s=stages[(i+ep)%len(stages)]
            if not walks[s]:walks[s]=perm(sorted(groups[s]))
            family=walks[s].pop();indices=groups[s][family];idx=indices[int(torch.randint(len(indices),(1,),generator=rng))]
            if i==0:order=[]
            order.append(idx)
        plans.append(perm(order))
    return plans
def fit(arm):
    joint=arm.endswith("_joint");big=arm.startswith("dual");hidden=arm.startswith("pi_hidden");expanded=arm.endswith("_expanded_A")
    if joint and not (BASES['J'] / 'markerless_f/physical_snapshot.json').is_file():
        raise FileNotFoundError('Run freeze_widths.py and export_f.py on the registered F episodes before joint training')
    folder=(BASES["J"] if joint else BASES["PP"])/arm;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.json').exists():return
    batches=(['B','D','A','G','En','F'] if joint else (['B','D','A'] if expanded else ['B','D']))
    train=records('train',batches);val=records('validation',['B','G','En','F'] if joint else ['B'])
    assert not {r['family_id'] for r in train}&{r['family_id'] for r in val}
    extra=augmentations();en_control={r['root_id'].removesuffix('-controlled')+'-natural':r for r in records('train',['Ec'])} if joint else {}
    epochs=12 if joint else (8 if expanded else 48)
    plan=batch_plan(train,epochs,joint,expanded);torch.manual_seed(28662)
    net=build_model(arm,joint)
    old=torch.load(Path(os.environ['ORGANIZED_ROOT'])/'weights/critic/original-3m.pt',map_location='cpu',weights_only=True)
    norm=old['normalizer'];base=None
    if expanded:base=BASES['PP']/arm.replace('_expanded_A','')/'best.pt'
    if joint:base=(Path(os.environ['ORGANIZED_ROOT'])/'weights/critic'/('single-stage-dual-mixed.pt' if big else 'original-3m.pt'))
    if base:load_trainable(net,torch.load(base,map_location='cpu',weights_only=True)['state_dict'],expand=joint)
    net.to('cuda')
    if big:
        # Only the last four blocks participate after the cached boundary.
        net.towers.sig.embeddings.cpu();net.towers.dino.embeddings.cpu()
        for block in list(net.towers.sig.encoder.layers[:-4])+list(net.towers.dino.encoder.layer[:-4]):block.cpu()
    norm={k:{n:a.cuda() for n,a in v.items()} for k,v in norm.items()}
    adapters=[p for n,p in net.named_parameters() if p.requires_grad and '.towers.' in '.'+n]
    other=[p for n,p in net.named_parameters() if p.requires_grad and '.towers.' not in '.'+n]
    opt=torch.optim.AdamW([{'params':other,'lr':1e-4}]+([{'params':adapters,'lr':1e-5}] if adapters else []),weight_decay=.001)
    visits=Counter();history=[];best=float('inf');best_ep=None;updates=0
    resume=folder/'resume.pt';private=BASES['R']/('resume-'+arm+'.pt')
    if private.exists():
        d=torch.load(private,map_location='cpu',weights_only=False);load_trainable(net,d['state']);opt.load_state_dict(d['optimizer']);history=d['history']
        visits.update(d['visits']);best=d['best'];best_ep=d['best_ep'];updates=d['updates'];torch.set_rng_state(d['cpu_rng']);torch.cuda.set_rng_state(d['gpu_rng'])
    elif expanded:
        prior=BASES['R']/('resume-'+arm.replace('_expanded_A','')+'.pt')
        visits.update(torch.load(prior,map_location='cpu',weights_only=False)['visits'])
        net.eval()
        with torch.inference_mode():baseline=aggregate([(r,loss(*observe(net,r,joint,big,hidden,norm)).item()) for r in val],False)
        best=baseline;best_ep=0
        torch.save(dict(state_dict=params(net),epoch=0,arm=arm,selection_loss=best),folder/'best.pt')
    options=dict(arm=arm,seed=28662,epochs=epochs,batch_roots=4,step_lr=1e-4,lora_lr=1e-5,rank=8,alpha=16,dropout=.05,grad_accumulation=4,weight_decay=.001,
        train=len(train),validation=len(val),train_families=len(set(r['family_id'] for r in train)),label_sources=batches,
        device=torch.cuda.get_device_name(),trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),total=sum(p.numel() for p in net.parameters()),
        base_checkpoint=None if base is None else '/'.join(base.parts[-2:]),family_weighting='within-stage families sampled uniformly' if joint else 'inverse natural training root count per layout',
        selection='lowest stage/family-equal development validation' if joint else 'lowest family-equal B validation')
    dump(folder/'config.json',options)
    counts=Counter(r['family_id'] for r in train);start=time.monotonic()
    for epoch in range(len(history)+1,epochs+1):
        net.train();order=plan[epoch-1];sums=[];model_changed=False
        for at in range(0,len(order),4):
            ids=order[at:at+4];opt.zero_grad(set_to_none=True)
            for i in ids:
                r=train[i];visits[r['uid']]+=1;use_mixed=('natural' not in arm and visits[r['uid']]%2==0)
                ctrl=extra.get(r['uid']) if use_mixed else None
                if use_mixed and r['root_id'] in en_control:r=en_control[r['root_id']]
                value=loss(*observe(net,r,joint,big,hidden,norm,ctrl))
                weight=1. if joint else len(train)/(len(counts)*counts[r['family_id']])
                (value*(weight/len(ids))).backward();sums.append(float(value.detach()))
            if not torch.isfinite(value):raise ValueError(f'nonfinite fit: {arm} {epoch} {at}')
            opt.step();updates+=1
        net.eval()
        with torch.inference_mode():
            value=aggregate([(r,loss(*observe(net,r,joint,big,hidden,norm)).item()) for r in val],joint)
        if value<best:
            best=value;best_ep=epoch;temp=folder/'best.tmp.pt'
            torch.save(dict(state_dict=params(net),epoch=epoch,arm=arm,selection_loss=value),temp);temp.replace(folder/'best.pt')
        history.append(dict(epoch=epoch,train_loss=float(np.mean(sums)),validation_loss=value,updates=updates,elapsed=time.monotonic()-start))
        dump(folder/'curve.json',history)
        temp=private.with_suffix('.tmp.pt');torch.save(dict(state=params(net),optimizer=opt.state_dict(),history=history,best=best,best_ep=best_ep,
            visits=dict(visits),updates=updates,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),temp);temp.replace(private)
        print(arm,epoch,updates,round(value,8),best_ep,round(time.monotonic()-start),flush=True)
    dump(folder/'done.json',dict(selected_epoch=best_ep,validation_loss=best,updates=updates,trainable=options['trainable'],parameters=options['total']))
if __name__=='__main__':
    import sys;torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    for arm in sys.argv[1:]:fit(arm)
