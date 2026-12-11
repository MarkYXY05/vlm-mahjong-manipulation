"""Balanced two-order geometries for the v1 benchmark; never uses policy outcomes."""
import copy
import itertools
import json
import os
from pathlib import Path
import numpy as np
import task_two_slot_v2 as vm

ROOT = Path(os.environ['ORGANIZED_ROOT'])
SIDES = ('a','b')
BASES = {'validation': 853310000, 'test': 865970000}

def create(split, index, offset=0, reserved=None):
    seed = int(reserved['layout_seed']) if reserved else BASES[split] + index * 100 + offset
    family = reserved['family_id'] if reserved else 'org1-{}-{:03d}'.format(split, index+1)
    backgrounds, mode, repeat = list(itertools.product((0,2,4), ('none','fixed','return'), range(4)))[index]
    kind = ('spatial','dots','bamboo','mixed')[(repeat + backgrounds//2 + ('none','fixed','return').index(mode)) % 4]
    stagger = bool(repeat % 2)
    proto = vm.make_entry(family, seed, 'a', 'development', 'ordinary' if mode=='none' else 'near_fit_obstacle')
    layout = proto['layout']
    rng = np.random.default_rng(seed)
    compact_side = SIDES[(repeat+index//4)%2]
    for s, row in layout['slots'].items():
        gap = float(rng.uniform(.0435,.0462) if s == compact_side else rng.uniform(.060,.074))
        row.update(nominal_clear_gap_m=gap, neighbor_center_distance_m=.030+gap, clearance_band='tidy' if s==compact_side else 'wide')
        if stagger:row['normal_stagger_m']=float(rng.uniform(.001,.003))*(1 if s=='a' else -1)
    xy = {}
    for i in range(backgrounds):
        # Independent standing props behind the two working rows, clear of both the incoming tile and the slot.
        x = float(rng.uniform(.160,.182)); y = (-.208,-.068,.068,.208)[i] + float(rng.uniform(-.009,.009))
        xy['a_background'+str(i+1)] = [x,y]
    layout['background_tiles'] = xy
    ids=vm.OBJECT_NAMES
    suit='bamboo' if kind=='bamboo' else 'dot'
    ranks = list(rng.permutation([1,2,4,5]).astype(int))
    faces = dict(zip(ids,['neutral']*5 if kind=='spatial' else [suit+'3']+[('bamboo' if kind=='mixed' and i>=2 else suit)+str(k) for i,k in enumerate(ranks)]))
    for i,n in enumerate(xy):faces[n]=('bamboo' if i%2==0 else 'dot')+'6'
    cases=[]
    for side in SIDES:
        i=1 if side=='a' else 3
        if kind=='spatial':
            dest='the pair on the '+('left' if side=='a' else 'right')+' in the fixed view'; incoming='isolated loose tile'
        else:
            show=lambda f: f[-1]+'-'+('bamboo' if f.startswith('bamboo') else 'dot')
            dest='the '+show(faces[ids[i]])+' and '+show(faces[ids[i+1]])+' tiles'
            incoming='isolated loose '+show(faces['incoming'])+' tile'
        tidy=side==compact_side
        order=f'Pick up the {incoming} and insert it upright between {dest}. '
        order+=('Leave that row tidy. If it needs correction, push an outer tile inward from its outside face. ' if tidy else 'Leave the target neighbors where they are as far as insertion permits. ')
        order+='Withdraw the open gripper and keep the inserted tile seated. Keep the other pair and background tiles upright and in place.'
        if mode=='fixed':order+=' Go around the amber blocker and leave it in place.'
        if mode=='return':order+=' If the amber blocker is in the way, park it temporarily and return it to its starting place before finishing.'
        cases.append(dict(case_id=family+'-'+side,family_id=family,seed=seed,split=split,slot=side,layout=copy.deepcopy(layout),faces=faces,language=order,
                          end_condition='tidy_withdraw' if tidy else 'insert_withdraw',domain=kind,box_permission=mode,background_count=backgrounds,
                          row_stagger=stagger,protected=list(ids[1:])+list(xy),stage_sequence=['pick','transport','insert','withdraw'],conditional_stages=(['bypass'] if mode=='fixed' else ['park','return'] if mode=='return' else [])+(['close'] if tidy else [])))
    return cases

def plan_offsets():
    """Allocate independent alternatives in family order before any rollout or native reset."""
    from scipy.spatial import cKDTree
    catalog=json.loads((ROOT/'evaluation/historical_geometry.json').read_text())
    historical=cKDTree(np.asarray(catalog['incoming_and_slot_xy_m']))
    existing_seeds=set(catalog['seeds'])
    prior=[]; result={}
    for split in ('validation','test'):
        for index in range(36):
            approved=[]; rejected=[]; points=[]
            nearby=cKDTree(np.asarray(prior)) if prior else None
            for offset in range(100):
                case=create(split,index,offset)[0];layout=case['layout']
                samples=np.array([list(layout['incoming_xy'])+list(s['center_xy']) for s in layout['slots'].values()])
                source_distance=float(historical.query(samples,p=np.inf)[0].min())
                other_distance=float(nearby.query(samples,p=np.inf)[0].min()) if nearby is not None else float('inf')
                if case['seed'] in existing_seeds or min(source_distance,other_distance)<=.005:
                    rejected.append(dict(seed=case['seed'],reason='within_5mm_of_registered_geometry'))
                    continue
                approved.append(offset);points.extend(samples.tolist())
                if len(approved)==4:break
            if len(approved)!=4:raise RuntimeError('Insufficient alternatives for '+case['family_id'])
            prior.extend(points);result[case['family_id']]=dict(approved_offsets=approved,geometry_rejections=rejected)
    return result
