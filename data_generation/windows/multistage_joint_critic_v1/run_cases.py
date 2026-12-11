"""Run independent reset episodes in separate LIBERO processes; resume from completed results."""
import argparse,fcntl,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scenes_f import DATA,read
def main():
    p=argparse.ArgumentParser();p.add_argument('arm');p.add_argument('--offset',type=int,default=0);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    cases=read(DATA/'registry.json')['cases'][a.offset:];root=Path(os.environ['J']);pub=Path(os.environ['ASTRA_PUBLIC']);r=Path(os.environ['R'])
    def one(e):
        if e['split']!='validation' and a.arm!='source':return
        name=e['case_id'];family=e.get('view_id',e['family_id'])
        registered=DATA/'families'/family/'reset.json'
        while not registered.is_file() or not (pub/'reset'/read(registered)['packet']/'response.json').is_file():time.sleep(1)
        dest=DATA/'episodes' if a.arm=='source' else root/'closed_loop'/a.arm
        locks=r/'episode_locks';locks.mkdir(exist_ok=True)
        lock=(locks/(a.arm+'-'+name)).open('a');fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/name/'result.json').is_file():lock.close();return
        file=r/'logs'/f'{a.arm}-{name}.log'
        with file.open('a') as f:rc=subprocess.call([sys.executable,str(Path(__file__).with_name('episode.py')),a.arm,name],stdout=f,stderr=subprocess.STDOUT)
        lock.close();print(name,a.arm,rc,flush=True)
        if rc:raise RuntimeError(str(file))
    with ThreadPoolExecutor(a.workers) as ex:list(ex.map(one,cases))
if __name__=='__main__':main()
