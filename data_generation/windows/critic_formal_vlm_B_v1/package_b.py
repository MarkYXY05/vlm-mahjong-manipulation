"""Copy completed evidence to the clean worktree and make digest-verified Git batches."""
from pathlib import Path
import json,os,subprocess,sys
p,j=map(Path,sys.argv[1:3]);base='3367670f7e48196471037a9035d60c81a0f67419';sub=Path('Project/outputs/libero_mahjong_v1/critic_formal_vlm_B_v1');out=j/sub
assert len(json.loads((p/'audit.json').read_text())['groups'])==500 and (p/'all_verified.done').exists()
subprocess.run([sys.executable,str(p/'method/technical_index.py'),str(p)],check=True)
out.mkdir(exist_ok=True,parents=True)
exclude=['__pycache__','*.pid','*.done','*.lock','*.queue','*.new','/locks/','/logs/finalize_local.sh','/audit_partial.json']
subprocess.run(['rsync','-a',*['--exclude='+name for name in exclude],str(p)+'/',str(out)+'/'],check=True)
subprocess.run([sys.executable,str(out/'method/check_package.py'),str(out)],check=True)
def git(*args,check=True):return subprocess.run(['git','-C',str(j),*args],capture_output=True,text=True,check=check)
def commit(message):
    if git('diff','--cached','--quiet',check=False).returncode:
        git('commit','-qm',message)
batch=[];size=0
def flush():
    global size
    if not batch:return
    for start in range(0,len(batch),100):git('add','-f','--',*batch[start:start+100])
    commit('Archive verified formal VLM evidence '+str(batch[0]).split('/')[-2]+' through '+str(batch[-1]).split('/')[-2]);batch.clear();size=0
# Keep pushes below network pack limits. Small receipt/index files enter the final commit.
for container in ['families','inbox','technical_interruptions','compact','sealed_points']:
    root=out/container
    if not root.is_dir():continue
    for item in sorted(root.iterdir()):
        total=sum(f.stat().st_size for f in item.rglob('*') if f.is_file()) if item.is_dir() else item.stat().st_size
        if size+total>75_000_000:flush()
        batch.append((sub/container/item.name).as_posix());size+=total
    flush()
git('add','-f','--',sub.as_posix());commit('Publish 2,000 formal VLM branches, raw trajectories, dual-view videos, and audited short prefixes')
tip=git('rev-parse','HEAD').stdout.strip()
assert len(git('status','--porcelain').stdout)==0
bundle=p.parent.parent/'mahjong-deliveries'/('critic-formal-B-'+tip+'.bundle')
git('bundle','create',str(bundle),'HEAD','^'+base)
print(tip,str(bundle),flush=True)
