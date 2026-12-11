"""Freeze a common physical reference approach per work order, entirely outside model inputs."""
import os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scenes_f import DATA,read,write,setup
def key(e):
    return '/'.join([str(e['seed']),e['slot']]+[str(round(e['layout']['slots'][s]['nominal_clear_gap_m']*1000)) for s in ('a','b')])
def measure(e):
    ep=DATA/'episodes'/e['case_id'];a=read(ep/'actual_sweep.json');env,obs,m,s=setup(e)
    try:g=float(m.accumulator.records[0]['geometry']['clear_gap_m'])
    finally:env.close()
    held=[row for row in a['by_frame'] if row[1]]
    measured=max([row[3] for row in held],default=None);planned=a['registered_width_m'];w=max(planned,measured or 0.)
    r=read(ep/'result.json');r['baseline']['width']=w;r['initial_open_required']=g<w
    if r['final'].get('geometry'):
        geom=r['final']['geometry'];geom.update(required=w,open=geom['gap']>=w)
    write(ep/'result.json',r)
    return key(e),dict(case=e['case_id'],split=e['split'],reference='source measured held ingress, including registered tile projection' if held else 'calibrated intended high-release posture; source never reached measured held ingress',
        gap_at_reset_m=g,planned_width_m=planned,source_measured_held_width_m=measured,frozen_width_m=w,source_frames=len(held),open_required_at_reset=g<w)
def branch_geometry(dest,result,base):
    w=base['width'];st=result['stage_at_root']
    if st=='open':
        with np.load(dest/'physics.npz') as a:
            foot=a['footprint'][::25];base_on=a['base_on_table'][::25]
        axis=np.array(base['axis']);i,j=base['which'];g=(foot[:,j]@axis).min(-1)-(foot[:,i]@axis).max(-1)
        ok=(g>=w)&base_on[:,i]&base_on[:,j];err=np.maximum(0,w-g)
    for key0,y in result['labels'].items():
        geom=y['geometry'];geom.update(required=w,open=geom['gap']>=w)
        if st!='open':continue
        end=int(key0);first=None;stable=0
        for n in range(1,end+1):
            stable=stable+1 if ok[n] else 0
            if not ok[0] and stable>=5:first=n;break
        y.update(first_handoff=None if first is None else dict(step=first,error=float(err[first])),new_stage_reached=first is not None,attained_at_end=bool(ok[end]),
            lost_after_handoff=first is not None and not ok[end],initial_error_m=float(err[0]),endpoint_error_m=float(err[end]),progress_m=float(err[0]-err[first if first is not None else end]))
def main():
    reg=read(DATA/'registry.json')['cases']
    with ProcessPoolExecutor(4) as ex:widths=dict(ex.map(measure,reg))
    assert len(widths)==len(reg);write(DATA/'work_order_widths.json',widths)
    for e in reg:
        p=DATA/'episodes'/e['case_id'];r=read(p/'result.json')
        for f in p.glob('roots/*/c?/result.json'):
            v=read(f);branch_geometry(f.parent,v,r['baseline']);write(f,v)
    paths=list((Path(os.environ['J'])/'closed_loop').glob('*/*/result.json'))
    by={v['case']:v for v in widths.values()}
    for p in paths:
        v=read(p);x=by[v['case']];v['baseline']['width']=x['frozen_width_m'];v['initial_open_required']=x['open_required_at_reset']
        g=v['final'].get('geometry')
        if g:g.update(required=x['frozen_width_m'],open=g['gap']>=x['frozen_width_m'])
        write(p,v)
    print('work orders',len(widths),'measured held ingress',sum(v['source_frames']>0 for v in widths.values()),'planned fallback',sum(v['source_frames']==0 for v in widths.values()),flush=True)
if __name__=='__main__':main()
