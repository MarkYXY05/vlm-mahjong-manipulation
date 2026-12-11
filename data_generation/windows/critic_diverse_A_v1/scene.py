"""Native LIBERO scenes with visual-only tile faces and physical background objects."""
import copy
import math
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import task_native as native
from physical_events import PhysicalEventMonitor,EventAccumulator

FACES=('dots1','dots4','dots6','bamboo2','bamboo3','red_middle')
def build_assets(directory):
    directory.mkdir(exist_ok=True)
    for typ in FACES:
        xml=ET.parse(str(native.HERE/'tasks/mahjong_tile.xml'));body=xml.find(".//body[@name='object']")
        for geom in list(body):
            if geom.get('name','').startswith('pip_'):body.remove(geom)
        def geom(name,**kwargs):
            ET.SubElement(body,'geom',dict(name=name,mass='0',contype='0',conaffinity='0',group='1',**kwargs))
        if typ.startswith('dots'):
            points={'dots1':[(0,0)],'dots4':[(-5,-7),(5,-7),(-5,7),(5,7)],
                 'dots6':[(y,z) for y in (-5,5) for z in (-10,0,10)]}[typ]
            for n,(y,z) in enumerate(points):
                geom('dot'+str(n),type='sphere',pos=f'.0102 {y/1000} {z/1000}',size='.0035' if typ=='dots1' else '.0024',rgba='.73 .07 .08 1' if n%3==0 else '.05 .17 .32 1')
        else:
            lines=[(y,-9,y,9) for y in ([-5,5] if typ=='bamboo2' else [-7,0,7])] if typ.startswith('bamboo') else [(-7,-6,7,-6),(-7,6,7,6),(-7,-6,-7,6),(7,-6,7,6),(0,-13,0,13)]
            for n,(y,z,yy,zz) in enumerate(lines):
                geom('stroke'+str(n),type='capsule',fromto=f'.0101 {y/1000} {z/1000} .0101 {yy/1000} {zz/1000}',size='.00155',
                     rgba='.03 .48 .16 1' if typ.startswith('bamboo') else '.78 .04 .06 1')
        # The same top-face registration mark on every tile. It does not encode its role.
        geom('top_ink',type='box',pos='0 0 .02003',size='.0045 .006 .00004',rgba='.85 .015 .80 1')
        xml.write(str(directory/(typ+'.xml')))
def coordinates(e):
    theta=e['row_yaw_rad'];along=np.array([-math.sin(theta),math.cos(theta)]);cross=np.array([math.cos(theta),math.sin(theta)])
    target=np.array(e['target_xy']);center=target+e['row_offset_m']*cross
    xyz={'incoming':e['incoming_xy'],'left':center-along*(e['gap_mm']/1000+.030)/2,'right':center+along*(e['gap_mm']/1000+.030)/2}
    xyz.update({'bg'+str(i):a for i,a in enumerate(e['background_xy'])})
    return xyz
def bddl(e,spec):
    places=coordinates(e);state=[];regions=[];groups={}
    for i,(name,pos) in enumerate(places.items()):
        x,y=pos;regions.append(f'({name}_start (:target main_table) (:ranges (({x-1e-6:.9f} {y-1e-6:.9f} {x+1e-6:.9f} {y+1e-6:.9f}))) (:rgba (0 0 0 0)))')
        state.append(f'(On {name} main_table_{name}_start)');groups.setdefault('tile_'+e['faces'][i],[]).append(name)
    tx,ty=e['target_xy'];regions.append(f'(target_region (:target main_table) (:ranges (({tx-.03:.9f} {ty-.04:.9f} {tx+.03:.9f} {ty+.04:.9f}))) (:rgba (0.10 0.55 0.85 0.35)))')
    objects=' '.join(' '.join(names)+' - '+group for group,names in groups.items())
    return f"(define (problem LIBERO_Mahjong_Manipulation) (:domain robosuite) (:language {spec.language.rstrip('.')}) (:regions {' '.join(regions)}) (:fixtures main_table - table) (:objects {objects}) (:obj_of_interest incoming) (:init {' '.join(state)}) (:goal (And (On incoming main_table_target_region))))"
class BesideEvents(EventAccumulator):
    def _selected(self,r):
        return bool(np.all(np.abs(r['footprint'][0]-self.spec.target_xy)<=np.asarray(self.spec.criteria['target_half_size_xy_m'])+1e-9))
def make(e,out):
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.base_object import OBJECTS_DICT
    from robosuite.models.objects import MujocoXMLObject
    native.register_native_task()
    for typ in set(e['faces']):
        key='tile_'+typ
        def init(self,name,joints=None,face=typ):
            MujocoXMLObject.__init__(self,str(out/'assets'/(face+'.xml')),name=name,joints=[dict(type='free',damping=.0005)] if joints is None else joints,obj_type='all',duplicate_collision_geoms=False)
            self.category_name='tile_'+face;self.rotation=(0.,0.);self.rotation_axis='z';self.object_properties={'vis_site_names':{}}
        OBJECTS_DICT[key]=type('Tile_'+typ,(MujocoXMLObject,),{'__init__':init})
    layout={k:e[k] for k in ('incoming_xy','target_xy','row_yaw_rad','tile_yaw_rad')};layout.update(layout_id=e['family'],neighbor_center_distance_m=.030+e['gap_mm']/1000)
    spec=native.make_task_spec('mahjong_gap_insert_v1',e['seed'],layout)
    spec.object_names=tuple(coordinates(e));spec.language=e['prompt'];spec.task_id='diverse_'+e['task']
    path=out/'scenes'/(e['family']+'.bddl')
    class Env(OffScreenRenderEnv):
        def reset(self):
            self.env.physical_monitor=None;obs=super().reset();m=PhysicalEventMonitor(self,spec)
            if e['task']=='beside':
                m.accumulator=BesideEvents(spec);m.update()
            self.physical_monitor=m;self.env.physical_monitor=m;m.attach();return obs
        def step(self,a):
            self.physical_monitor.action=np.asarray(a,dtype=float).copy();return super().step(a)
    spec.bddl_path=str(path)
    if not path.exists():path.write_text(bddl(e,spec))
    np.random.seed(e['seed'])
    env=Env(bddl_file_name=str(path),task_spec=spec,robots=['Panda'],camera_names=['agentview','robot0_eye_in_hand'],camera_heights=256,camera_widths=256,control_freq=20,initialization_noise=None)
    env.seed(e['seed']);return env,spec
