"""Numbered, physically free tiles for paired direct/open-first LIBERO orders."""
import copy
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from scene import task_two_slot_v2 as base

REQUIRED_GAP = .046
CLOSED_SIDE_GAP = .009
NUMERALS = ('', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')
SEGMENTS = ('ab cdef'.replace(' ', ''), 'bc', 'abdeg', 'abcdg', 'bcfg',
            'acdfg', 'acdefg', 'abc', 'abcdefg', 'abcdfg')


def make_case(i, slot, split='development'):
    if split not in ('development','train') or i < 1 or (split=='development' and i>12) or (split=='train' and i not in (2,4)):
        raise ValueError('Expected a registered development or training layout')
    seed=(96911000 if split=='development' else 73113000)+i
    family=(f'multistage-vm-development-{i:03d}' if split=='development'
            else f'right-entry-extra-train-{i:03d}')
    profile=None if split=='development' else 'near_fit_staggered'
    entry=base.make_entry(family,seed,slot,split,profile)
    rng=random.Random(seed+10000)
    primary='a' if i%2 else 'b'
    primary_direct=i<=4 if split=='development' else i%3==0
    rank=(4,5,6)[(i-1)%3]
    middle='a' if rng.randrange(2) else 'b'
    faces={'incoming':rank}
    for side,desc in entry['layout']['slots'].items():
        direct=primary_direct if side==primary else not primary_direct
        gap=(.0465 if i%4==0 else rng.uniform(.060,.073)) if direct else rng.uniform(.011,.025)
        desc.update(nominal_clear_gap_m=gap,neighbor_center_distance_m=.030+gap,
                    clearance_band='requires_open' if not direct else 'direct')
        spread=1 if side==middle else 2
        faces[side+'_left'],faces[side+'_right']=rank-spread,rank+spread
    lo,hi=(NUMERALS[faces[slot+s]] for s in ('_left','_right'))
    text=(f'Place the loose {NUMERALS[rank]} tile between the {lo} and {hi} tiles. '
          'Make room if needed, close up that row, then withdraw. Keep the tiles upright and leave the other row in place.')
    entry.update(case_id=family+('-' if split=='development' else '-numbered-')+slot,slot=slot,language=text,faces=faces,primary_slot=primary,
                 primary_order=slot==primary,required_gap_m=REQUIRED_GAP,allowed_side_gap_m=CLOSED_SIDE_GAP)
    return entry


def face_assets():
    directory=Path(__file__).resolve().parent/'numbered_tiles_v2'
    directory.mkdir(exist_ok=True)
    # The rank appears in identical dark ink on both broad faces and the top.
    # Only visual geoms change. The one original collision box retains its mass.
    segments={'a':(0,1,True),'b':(1,.5,False),'c':(1,-.5,False),
              'd':(0,-1,True),'e':(-1,-.5,False),'f':(-1,.5,False),'g':(0,0,True)}
    paths={}
    for rank in range(1,10):
        dest=directory/f'rank_{rank}.xml';paths[rank]=dest
        if dest.is_file(): continue
        tree=ET.parse(base.HERE/'assets/mahjong_tile_neutral.xml')
        body=tree.find(".//body[@name='object']")
        for geom in list(body):
            if geom.get('name','').startswith('pip_'): body.remove(geom)
        for seg in SEGMENTS[rank]:
            y,z,h=segments[seg]
            for face in ('front','back','top'):
                if face=='top':
                    pos=(-z*.006,-y*.007,.02012)
                    size=(.001 if h else .0033,.0075 if h else .0012,.0001)
                else:
                    sign=1 if face=='front' else -1
                    pos=(sign*.0102,-sign*y*.007,z*.012)
                    size=(.00015,.008 if h else .0015,.0017 if h else .0068)
                ET.SubElement(body,'geom',name=face+'_'+seg,type='box',
                              pos=' '.join(map(str,pos)),size=' '.join(map(str,size)),mass='0',
                              rgba='.10 .12 .13 1',group='1',contype='0',conaffinity='0')
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=directory,delete=False) as tmp:
            tree.write(tmp)
        Path(tmp.name).replace(dest)
    return paths


def prepare(e):
    import numpy as np
    from libero.libero.envs.base_object import OBJECTS_DICT
    from robosuite.models.objects import MujocoXMLObject
    base.register_native_task()
    for rank,path in face_assets().items():
        category='mahjong_number_'+str(rank)
        if category in OBJECTS_DICT: continue
        class NumberTile(MujocoXMLObject):
            def __init__(self,name,joints=None,_path=path,_category=category):
                super().__init__(str(_path),name=name,joints=[dict(type='free',damping=.0005)] if joints is None else joints,
                                 obj_type='all',duplicate_collision_geoms=False)
                self.category_name=_category; self.rotation=(0.,0.); self.rotation_axis='z'
                self.object_properties={'vis_site_names':{}}
        OBJECTS_DICT[category]=NumberTile
    original=base.make_entry(e['family_id'],e['seed'],e['slot'],e['split'])
    spec=base.make_task_spec(original)
    spec.layout=copy.deepcopy(e['layout']);spec.slots=spec.layout['slots']
    spec.language=e['language'];slot=spec.slots[e['slot']]
    spec.target_xy=slot['center_xy']
    obj_line=' '.join(base.OBJECT_NAMES)+' - mahjong_two_slot_tile'
    object_types='\n    '.join(name+' - mahjong_number_'+str(e['faces'][name]) for name in base.OBJECT_NAMES)
    body=base.task_bddl(spec).replace(obj_line,object_types)
    np.random.seed(e['seed'])
    env,_=base.make_native_task(e,task_spec=spec,bddl_text=body)
    obs=env.reset()
    permissions={'may_translate':list(slot['neighbors']),'keep_upright':list(base.PROTECTED_NAMES),
                 'keep_in_place':[n for n in base.PROTECTED_NAMES if n not in slot['neighbors']]}
    s=spec.as_dict()
    s.update(row_axis=slot['row_axis_xy'],incoming_index=0,target_pair=slot['neighbors'],
             required_gap_m=REQUIRED_GAP,allowed_side_gap_m=CLOSED_SIDE_GAP,
             stage_permissions=permissions,order=e['language'])
    return env,obs,env.physical_monitor,s
