"""Check source geometry seeds against every published Mac train/development enrollment."""
import copy,csv,json,os
from pathlib import Path
from scenes_f import DATA,F,make_orders,read,write
def main():
    doc=read(DATA/'registry.json')
    if 'overlap_audit' in doc:return
    original=doc['cases'];write(DATA/'registration_initial.json',doc)
    prev={}
    for f in sorted(Path(os.environ['MACOUT']).glob('two_slot*/registry.json'))+[Path(os.environ['MACOUT'])/'two_slot_right_entry_v1/additional_training.json']:
        for e in read(f).get('cases',[]):
            assert e['split'] in ('train','validation','development','dev')
            prev[e['seed']]=dict(family=e['family_id'],split=e['split'],source=f.parent.name)
    reserved=list(csv.DictReader((F/'handoff_inputs/reservations_train_validation.csv').open()))
    added=[];overlaps={}
    for i in range(0,len(original),2):
        e=original[i]
        if e['seed'] not in prev:continue
        hit=prev[e['seed']];assert hit['split']==e['split']
        overlaps[e['family_id']]=hit
        for x in original[i:i+2]:x['canonical_family']=hit['family'];x['prior_development_geometry']=True
        avail=[r for r in reserved if r['split']==e['split'] and int(r['layout_seed']) not in prev and int(r['layout_seed']) not in {c['seed'] for c in original+added}]
        replacement=avail[-1];orders=make_orders(e['split'],(i//2 if i<48 else (i-48)//2),replacement)
        if e['split']=='validation':
            # Hold out one face/instruction combination before its first reset: five bamboo is the loose tile only here.
            for x in orders:
                x['domain']='heldout_five_bamboo';x['faces']=dict(zip(('incoming','a_left','a_right','b_left','b_right'),('bamboo5','bamboo4','bamboo6','bamboo2','bamboo3')))
                pair='4-bamboo and 6-bamboo' if x['slot']=='a' else '2-bamboo and 3-bamboo'
                x['language']='Insert the loose five-bamboo tile between the '+pair+' tiles. Move those outer tiles only as needed to make room, close that row, withdraw, and keep the other pair in place and upright.'
        added+=orders
    variants=[]
    for name in ('F-native-vlm-train-177','F-native-vlm-train-182'):
        for e in [c for c in original if c['family_id']==name]:
            v=copy.deepcopy(e);v['case_id']=name+'-gap-'+e['slot'];v['view_id']=name+'-gap';v['paired_geometry_only']=name
            slot=v['layout']['slots']['a'];g=.055 if slot['nominal_clear_gap_m']<=.030 else .024
            slot.update(nominal_clear_gap_m=g,neighbor_center_distance_m=.03+g)
            variants.append(v)
    for c in original+added+variants:
        for slot in c['layout']['slots'].values():slot['clearance_band']='F_nominal_%d_mm'%round(1000*slot['nominal_clear_gap_m'])
    doc.update(cases=original+added+variants,overlap_audit=overlaps,
        primary_split='Initial 24/6 reservation cohort retained. Three train and one dev seed have same-split Mac ancestors. Add 3 new train seeds and 1 new dev seed for 24/6 genuinely new source geometries. Two train-only aperture variants share their original family. No sealed table.',
        evaluation='All 14 registered validation orders on 7 geometries plus a separate unseen-geometry subset of 12 orders on 6. No outcome-based replacement.')
    write(DATA/'registry.json',doc)
    print('prior geometries',overlaps,'new cases',[(e['case_id'],e['seed']) for e in added+variants],flush=True)
if __name__=='__main__':main()
