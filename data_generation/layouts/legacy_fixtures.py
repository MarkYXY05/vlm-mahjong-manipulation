"""Realize unused historical reservations with their original seed, retaining every admission decision."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from build_fixtures import capture,Ineligible
from new_orders import ROOT,create

def capture_pair(args):
    reservation,index=args
    split='test' if reservation['split']=='test_reserved' else 'validation'
    cases=create(split,index%36,reserved=reservation)
    try:values=[capture(c) for c in cases]
    except (Ineligible,ValueError) as ex:return reservation['family_id'],str(ex)
    if not np.allclose(values[0][0],values[1][0],rtol=0,atol=1e-12) or any(not np.array_equal(values[0][i],values[1][i]) for i in (1,2)):
        raise RuntimeError('Unmatched reset: '+reservation['family_id'])
    out=ROOT/'evaluation/fixtures_reserved'/split/reservation['family_id'];out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'reset.npz',state=values[0][0],fixed_rgb=values[0][1],wrist_rgb=values[0][2])
    for case,value in zip(cases,values):
        case['preflight']=value[3];case['reset']=str((out/'reset.npz').relative_to(ROOT))
    (out/'orders.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    return reservation['family_id'],None

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    reserved=list(csv.DictReader((ROOT/'evaluation/legacy_reservations.csv').open()))
    families=[json.loads(l) for l in (ROOT/'training_data/native_critic/provenance/family_registry.jsonl').read_text().splitlines()]
    hist=json.loads((ROOT/'evaluation/historical_geometry.json').read_text())
    prior=list(hist['incoming_and_slot_xy_m'])
    for f in sorted((ROOT/'evaluation/fixtures').glob('*/*/orders.json')):
        c=json.loads(f.read_text())[0];prior.extend([c['layout']['incoming_xy']+s['center_xy'] for s in c['layout']['slots'].values()])
    status={}; jobs=[]
    for r in reserved:
        seed=int(r['layout_seed']);fam=r['family_id']
        linked=sorted({q['family_group'] for q in families if q['seed']==seed and q['source']!='VM-reservation'})
        status[fam]=dict(**r,original_seed=seed,linked_families=linked)
        if r['split']=='train' or linked:
            status[fam]['disposition']='linked_existing_registration' if linked else 'training_reservation';continue
        idx=int(fam.rsplit('-',1)[1])-1;split='test' if r['split']=='test_reserved' else 'validation'
        c=create(split,idx%36,reserved=r)[0];layout=c['layout'];points=[layout['incoming_xy']+s['center_xy'] for s in layout['slots'].values()]
        if cKDTree(prior).query(points,p=np.inf)[0].min()<=.005:
            status[fam]['disposition']='hold_near_existing_geometry';continue
        prior.extend(points);jobs.append((r,idx))
    with ProcessPoolExecutor(a.workers) as pool:
        for fam,reason in pool.map(capture_pair,jobs):
            status[fam]['disposition']='hold_native_preflight' if reason else 'realized_from_original_seed'
            if reason:status[fam]['reason']=reason
            print(fam,status[fam]['disposition'],flush=True)
    (ROOT/'training_data/native_critic/provenance/reservation_audit.jsonl').write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in status.values()))
if __name__=='__main__':main()
