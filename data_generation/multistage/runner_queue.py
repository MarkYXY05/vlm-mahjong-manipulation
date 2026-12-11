"""Bounded approved source queue; uses an existing container and actor only."""
import argparse
import fcntl
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from multi_scene import make_case


def now():return datetime.now(timezone.utc).isoformat()
def write(path,payload):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2)+'\n');temp.replace(path)


def live_workers():
    found=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if args and b'python' in Path(os.fsdecode(args[0])).name.encode() and any(a.endswith(b'/runner_multistage.py') for a in args):
            found.append(int(proc.name))
    return found


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('out',type=Path)
    parser.add_argument('--max-workers',type=int,choices=(1,2,3,4),default=4)
    parser.add_argument('--url',default='ws://127.0.0.1:8036')
    parser.add_argument('--protocol-root',type=Path)
    parser.add_argument('--include-initial',action='store_true',help='Include the four initially dispatched orders for a new machine/output directory')
    parser.add_argument('--resume',action='store_true',help='Resume this identical queue; completed cases skip, incomplete attempts remain protected')
    args=parser.parse_args();out=args.out
    plan=[(2,'a','train')]+[(i,'a' if i%2 else 'b','development') for i in (2,3,4,6,7,8,9,10,11,12)]
    if args.include_initial:plan=[(5,'a','development'),(1,'a','development'),(2,'b','train'),(4,'b','train')]+plan
    out.mkdir(parents=True,exist_ok=True)
    guard=(out/'.queue.lock').open('a')
    try:fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another dispatcher owns this output queue')
    path=out/'queue_registration.json'
    entries=[make_case(i,slot,split) for i,slot,split in plan]
    out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
    if path.exists():
        old=json.loads(path.read_text())
        if not args.resume or old['queued']!=entries:
            raise RuntimeError('An approved queue already exists; use --resume only for the identical registered cases')
    else:write(path,dict(created_utc=now(),max_workers=args.max_workers,queued=entries,
        existing_orders=['multistage-vm-development-001-a','multistage-vm-development-005-a',
                         'right-entry-extra-train-002-numbered-b','right-entry-extra-train-004-numbered-b'],
        no_restart=True,no_new_resources=True,actor='existing loopback 8036',
        selection='All remaining ten primary development orders plus the authorized opposite train-002 order'))
    pending=list(zip(plan,entries));jobs={};finished=[]
    while pending or jobs or live_workers():
        for case,(process,stream) in list(jobs.items()):
            code=process.poll()
            if code is not None:
                stream.close();finished.append(dict(case_id=case,exit_code=code,ended_utc=now(),
                    result_present=(out/'episodes'/case/'result.json').is_file()))
                del jobs[case]
        live=live_workers()
        while pending and len(live)<args.max_workers:
            (i,slot,split),entry=pending.pop(0);case=entry['case_id']
            if (out/'episodes'/case/'result.json').exists():
                finished.append(dict(case_id=case,already_completed=True));continue
            stream=(out/'logs'/(case+'.log')).open('wb')
            cmd=[sys.executable,'-u',str(Path(__file__).with_name('runner_multistage.py')),str(out),
                 '--index',str(i),'--slot',slot,'--split',split,'--url',args.url]
            if args.protocol_root is not None:cmd+=['--protocol-root',str(args.protocol_root)]
            process=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            jobs[case]=(process,stream);live.append(process.pid)
            print('QUEUE_START',case,process.pid,now(),flush=True)
        write(out/'queue_status.json',dict(updated_utc=now(),live_pids=live,
              pending=[e['case_id'] for _,e in pending],finished=finished))
        if not pending and not jobs and not live:break
        time.sleep(5)
    print('QUEUE_COMPLETE',now(),flush=True)


if __name__=='__main__':main()
