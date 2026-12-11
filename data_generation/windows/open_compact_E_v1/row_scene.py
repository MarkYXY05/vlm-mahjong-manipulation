"""Narrow physical row in the native six-face LIBERO scene."""
import copy
import numpy as np
import task_native as native
from scene import coordinates,bddl
from physical_events import PhysicalEventMonitor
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
    layout['row_center_offset_m']=0.
    if not .040<=layout['neighbor_center_distance_m']<=.060 or not 0<=e['seed']:
        raise ValueError('The opening task requires a narrow gap at reset and a nonnegative seed')
    spec=native.TaskSpec('mahjong_open_insert_compact_v1',e['seed'],e['prompt'],list(e['target_xy']),
                         layout,tuple(coordinates(e)),('left','right'),copy.deepcopy(native.CRITERIA))
    path=out/'scenes'/(e['family']+'.bddl')
    class Env(OffScreenRenderEnv):
        def reset(self):
            self.env.physical_monitor=None;obs=super().reset();m=PhysicalEventMonitor(self,spec)
            self.physical_monitor=m;self.env.physical_monitor=m;m.attach();return obs
        def step(self,a):
            self.physical_monitor.action=np.asarray(a,dtype=float).copy();return super().step(a)
    spec.bddl_path=str(path)
    if not path.exists():path.write_text(bddl(e,spec))
    np.random.seed(e['seed'])
    env=Env(bddl_file_name=str(path),task_spec=spec,robots=['Panda'],camera_names=['agentview','robot0_eye_in_hand'],camera_heights=256,camera_widths=256,control_freq=20,initialization_noise=None)
    env.seed(e['seed']);return env,spec
