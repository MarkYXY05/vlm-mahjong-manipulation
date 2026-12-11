"""Cache only the fixed blocks before either first trainable attention block."""
from functools import lru_cache
import json,os,re,sys,time
from pathlib import Path
import torch
from data import records,load_arrays,BASES,dump
from networks import Towers
def file_for(row):
    return BASES['R']/'prefix'/(row['uid'].replace(':','__')+'.pt')
@lru_cache(maxsize=1000)
def read_prefix(path):
    return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
def build(rows):
    todo=[r for r in rows if not file_for(r).is_file()]
    if not todo:return
    m=Towers().to('cuda').eval();start=time.monotonic()
    for i in range(0,len(todo),4):
        chunk=todo[i:i+4];rgb=torch.stack([torch.from_numpy(load_arrays(r['path'])['scene_rgb']) for r in chunk]).cuda().float()/255
        with torch.inference_mode(),torch.autocast('cuda',torch.bfloat16):p=m.prefix(rgb)
        for j,r in enumerate(chunk):
            dest=file_for(r);dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp.pt')
            torch.save({k:v[j*4:j*4+4].cpu().clone() for k,v in p.items()},tmp);tmp.replace(dest)
        if i%80==0:print('prefix',i+len(chunk),len(todo),round(time.monotonic()-start),flush=True)
    del m
if __name__=="__main__":
    batches=sys.argv[1:] or ['B','D','A','C','G','En','Ec','F']
    build(records('train',batches)+records('validation',batches))
