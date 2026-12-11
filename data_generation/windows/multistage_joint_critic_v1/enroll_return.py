"""A training-only addendum for actually reached return decisions omitted by the two-root quota."""
import os,shutil
from pathlib import Path
import numpy as np
from scenes_f import DATA,read,write,setup
from episode import Guide,tojson
from live_input import estimated
def main():
    reg=read(DATA/'registry.json');prior=DATA/'return_addendum.json'
    evidence=read(prior)['roots'] if prior.is_file() else []
    for e in reg['cases']:
        ep=DATA/'episodes'/e['case_id'];s=read(ep/'result.json')
        if e['split']!='train':continue
        ds=read(ep/'decisions.json');dec=[d for d in ds if d['stage']=='return']
        if not dec:continue
        registered=[read(p) for p in ep.glob('roots/*/root.json')]
        if any(r['stage']=='return' for r in registered):continue
        cal=read(DATA/'families'/e.get('view_id',e['family_id'])/'reset.json')['calibration']
        hist=read(ep/'visual_history.json');scratch=Path(os.environ['R'])/'source_scratch'/e['case_id']
        with np.load(ep/'trajectory.npz') as a:states=a['states']
        env,obs,m,spec=setup(e);eligible=[]
        try:
            pix=None;seated=False
            for i,c in enumerate(hist):
                raw=read(ep/'vlm'/('reset' if i==0 else f'{i:02d}')/'response.json');choice=c['answer']
                if i:seated=bool(choice.get('seated',seated))
                loc,pix=estimated(raw,choice,cal,pix)
                if choice['stage']!='return':continue
                nxt=hist[i+1]['frame'] if i+1<len(hist) else len(states)
                for d in dec:
                    n=d['frame'];src=scratch/str(n)
                    if not c['frame']<=n<nxt or not (src/'observation.npz').is_file():continue
                    env.sim.set_state_from_flattened(states[n]);env.sim.forward();r=m.sample();guide=Guide(env,choice,loc,cal);pad,ap=guide.robot.pad_pose()
                    contact=bool(r['aisle_box_contact'][0]);physical=s['first_events'].get('inserted',len(states))<=n
                    with np.load(src/'proposals.npz') as z:
                        np.testing.assert_array_equal(z['actions'][:,:5],np.array(d['proposals']));np.testing.assert_array_equal(z['seeds'],d['seeds'])
                    meta=dict(stage='return',choice=choice,frame=n,query=d['query'],loc=loc,pixels=pix,guide=guide.snapshot(),at_contact=contact,visual_seated=seated,
                        physical_seated=physical,pad=pad.tolist(),aperture=ap,stage_point=None if guide.stop is None else guide.stop.tolist(),seeds=d['seeds'],
                        source_first_steps=d['first_steps'],enrollment='first reached return with confirmed contact, else first actual return; train only after stage-coverage audit before branch outcomes')
                    eligible.append((contact,n,meta))
        finally:env.close()
        assert eligible
        _,n,meta=sorted(eligible,key=lambda x:(not x[0],x[1]))[0];idx=s['stage_roots'];g=ep/'roots'/str(idx);g.mkdir(parents=True,exist_ok=True)
        for fn in ('history.npz','proposals.npz','observation.npz'):shutil.copyfile(scratch/str(n)/fn,g/fn)
        write(g/'root.json',tojson(meta));s['stage_roots']=idx+1;write(ep/'result.json',s)
        evidence.append(dict(case=e['case_id'],family=e['family_id'],stage='return',frame=n,root=idx,other_recorded_return_queries=[d['frame'] for d in dec]))
    if evidence:write(DATA/'return_addendum.json',dict(rule='original cohort and all validation arms retained; add one raw, reached return training root per case with the sensor archive. No branch labels used for enrollment.',roots=evidence))
if __name__=='__main__':main()
