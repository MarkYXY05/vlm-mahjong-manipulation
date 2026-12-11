"""Read the pinned Windows/Mac source epochs directly from a local Git object store."""
import argparse
import collections
import csv
import gzip
import io
import json
import os
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

parser=argparse.ArgumentParser(description='Rebuild the canonical manifests and arrays from their original Git objects.')
parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--destination',required=True,type=Path)
options=parser.parse_args()
repo_root=options.repo.resolve();O=options.destination.resolve()
if O.exists() and any(O.iterdir()):parser.error('Use an empty output directory for regeneration')
O.mkdir(parents=True,exist_ok=True)
repo='https://github.com/MarkYXY05/libero-mahjong-steering'
P='Project/outputs/libero_mahjong_v1/'
win='535108d72857fe8468394076de8d37d063697a82'
mac='de1a46fbda7150db393148707337a569cf3e3346'
def git(*args):return subprocess.check_output(['git','-C',str(repo_root),*args])
def inventory(c):
    files={}
    for row in git('ls-tree','-rzl',c).split(b'\0'):
        if row:
            head,path=row.split(b'\t',1);_,_,oid,n=head.split();files[path.decode()]=(oid.decode(),int(n))
    return files
trees={commit:inventory(commit) for commit in (win,mac)}
reader=subprocess.Popen(['git','-C',str(repo_root),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def raw(commit,path):
    oid=trees[commit][path][0];reader.stdin.write((oid+'\n').encode());reader.stdin.flush()
    header=reader.stdout.readline().split();data=reader.stdout.read(int(header[-1]))
    assert reader.stdout.read(1)==b'\n'
    return data
def j(c,p):return json.loads(raw(c,p))
def jl(c,p):return [json.loads(line) for line in raw(c,p).splitlines() if line.strip()]
def table(c,p):return list(csv.DictReader(io.StringIO(raw(c,p).decode('utf-8-sig'))))
def uri(c,p):return f'{repo}/blob/{c}/{p}'
def file(path,value):
    dest=O/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(value)
def lines(path,values):file(path,''.join(json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n' for v in values).encode())
def save(path,value):file(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
