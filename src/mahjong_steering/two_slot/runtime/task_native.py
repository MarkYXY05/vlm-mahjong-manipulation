"""Custom mahjong tasks inside pinned LIBERO; no action or image conversion.

The caller owns enrollment and all three sequential policy gates. Importing this
module does not import a simulator, start a policy, or advance a scene.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import os


TASK_IDS = ('mahjong_single_place_v1', 'mahjong_gap_insert_v1')
COMPACTION_TASK = 'mahjong_open_insert_compact_v1'
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
RUNTIME = Path(os.environ.get('TWO_SLOT_V2_CACHE', Path.cwd() / '.work' / 'scenes'))
CRITERIA = dict(version='native_mahjong_support_pilot_v2_recoverable_incoming', stable_window_s=1.0,
                stable_position_extent_m=.002, stable_rotation_from_start_deg=3.,
                side_support_duration_s=.12, grasp_duration_s=.10,
                lift_clearance_m=.010, transport_distance_m=.030,
                target_half_size_xy_m=[.030,.040], tile_height_m=.040,
                tile_half_size_xyz_m=[.010,.015,.020], tile_mass_kg=.035,
                incoming_ever_fall_policy='diagnostic; successful self-recovery is permitted',
                protected_ever_fall_policy='latched task violation, including subsequent recovery',
                classification_status='development physical validation; not frozen blind criteria')


@dataclass(eq=True)
class TaskSpec:
    task_id: str
    seed: int
    language: str
    target_xy: list
    layout: dict
    object_names: tuple
    protected_names: tuple
    criteria: dict
    bddl_path: str = ''

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key in ('object_names','protected_names'): data[key] = tuple(data[key])
        return cls(**data)


def make_task_spec(task_id, seed, layout=None):
    if task_id not in (*TASK_IDS, COMPACTION_TASK): raise ValueError('Unknown custom task: '+str(task_id))
    if not isinstance(seed, int) or seed < 0: raise ValueError('Seed must be a nonnegative integer')
    config = dict(layout_id='nominal', incoming_xy=[-.10,-.18], target_xy=[0.,.12],
                  row_yaw_rad=0., tile_yaw_rad=0., neighbor_center_distance_m=.110)
    if task_id == COMPACTION_TASK:
        config.update(neighbor_center_distance_m=.057, row_center_offset_m=-.0265)
    if layout:
        extra = set(layout)-set(config)
        if extra: raise ValueError('Unknown layout fields: '+str(sorted(extra)))
        config.update(layout)
    for key in ('incoming_xy','target_xy'):
        if len(config[key]) != 2 or not all(math.isfinite(float(x)) and abs(x)<.4 for x in config[key]):
            raise ValueError('Invalid table coordinates: '+key)
        config[key] = [float(x) for x in config[key]]
    for key in ('row_yaw_rad','tile_yaw_rad','neighbor_center_distance_m'):
        if not math.isfinite(float(config[key])): raise ValueError('Nonfinite layout')
        config[key] = float(config[key])
    if task_id == COMPACTION_TASK:
        if not (.040 <= config['neighbor_center_distance_m'] <= .060 and
                math.isfinite(config['row_center_offset_m']) and abs(config['row_center_offset_m']) <= .050):
            raise ValueError('Invalid initial geometry for the narrow opening task')
    elif config['neighbor_center_distance_m'] < .080:
        raise ValueError('Initial pilot requires >=50mm physical gap for the 30mm tile')
    gap = task_id != TASK_IDS[0]
    return TaskSpec(task_id, seed,
                    'Place the loose mahjong tile in the gap between the two standing tiles.' if gap else
                    'Place the loose mahjong tile on the marked spot.',
                    list(config['target_xy']), config,
                    ('incoming','left','right') if gap else ('incoming',),
                    ('left','right') if gap else (), json.loads(json.dumps(CRITERIA)))


def task_bddl(spec):
    """Emit BDDL with +/-1 micrometer reset regions, never late teleports."""
    x,y = spec.layout['incoming_xy']; tx,ty = spec.target_xy
    a = spec.layout['row_yaw_rad']; row = (-math.sin(a), math.cos(a))
    positions = {'incoming':(x,y)}
    for name, sign in (('left',-1),('right',1)):
        if name in spec.object_names:
            d=sign*spec.layout['neighbor_center_distance_m']/2+spec.layout.get('row_center_offset_m',0.)
            positions[name]=(tx+d*row[0],ty+d*row[1])
    regions=[]
    for name,(px,py) in positions.items():
        # Native region visual geometry must have positive size. The registered
        # seed deterministically draws this explicit +/-1 micrometer tolerance.
        regions.append('    (%s_start (:target main_table) (:ranges ((%.9f %.9f %.9f %.9f))) (:rgba (0 0 0 0)))' % (name,px-1e-6,py-1e-6,px+1e-6,py+1e-6))
    hx,hy=spec.criteria['target_half_size_xy_m']
    regions.append('    (target_region (:target main_table) (:ranges ((%.9f %.9f %.9f %.9f))) (:rgba (0.10 0.55 0.85 0.35)))' % (tx-hx,ty-hy,tx+hx,ty+hy))
    # LIBERO's BDDL parser groups one category per declaration; repeating the
    # category would overwrite the earlier objects instead of accumulating them.
    category = spec.criteria.get('tile_category', 'mahjong_tile')
    objects='    %s - %s' % (' '.join(spec.object_names), category)
    init='\n'.join('    (On %s main_table_%s_start)' % (name,name) for name in spec.object_names)
    return '''(define (problem LIBERO_Mahjong_Manipulation)
  (:domain robosuite)
  (:language %s)
  (:regions
%s
  )
  (:fixtures main_table - table)
  (:objects
%s
  )
  (:obj_of_interest incoming)
  (:init
%s
  )
  (:goal (And (On incoming main_table_target_region)))
)\n''' % (spec.language.rstrip('.'), '\n'.join(regions), objects, init)


def register_native_task():
    """Use LIBERO's extension registries; upstream source remains unchanged."""
    import numpy as np
    from robosuite.models.objects import MujocoXMLObject
    from libero.libero.envs.base_object import OBJECTS_DICT
    from libero.libero.envs.bddl_base_domain import TASK_MAPPING
    # This pinned LIBERO decorator intentionally returns None; obtain the actual
    # registered class from TASK_MAPPING, not the decorated module symbol.
    from libero.libero.envs.problems import libero_tabletop_manipulation
    from libero.libero.envs.regions import REGION_SAMPLERS
    from libero.libero.envs.regions.workspace_region_sampler import TableRegionSampler
    if 'libero_mahjong_manipulation' in TASK_MAPPING: return

    class MahjongTile(MujocoXMLObject):
        asset_name = 'mahjong_tile'
        def __init__(self, name, joints=None):
            super().__init__(str(HERE/'tasks'/(self.asset_name+'.xml')),name=name,
                             joints=[dict(type='free',damping=.0005)] if joints is None else joints,
                             obj_type='all',duplicate_collision_geoms=False)
            self.category_name=self.asset_name; self.rotation=(0.,0.); self.rotation_axis='z'
            self.object_properties={'vis_site_names':{}}

    class PointTableSampler(TableRegionSampler):
        def __init__(self,*args,**kwargs):
            kwargs['ensure_object_boundary_in_range']=False
            super().__init__(*args,**kwargs)

        def _sample_quat(self):
            # Native free-joint qpos is wxyz. Do not inherit the scanned-object
            # sampler's historical asset-orientation convention for this box.
            angle=float(np.random.uniform(min(self.rotation),max(self.rotation)))
            return np.array([np.cos(angle/2),0.,0.,np.sin(angle/2)])

    class Libero_Mahjong_Manipulation(TASK_MAPPING['libero_tabletop_manipulation']):
        def __init__(self,*args,task_spec=None,**kwargs):
            self.task_spec=task_spec; self.physical_monitor=None
            super().__init__(*args,**kwargs)

        def _load_objects_in_arena(self,arena):
            super()._load_objects_in_arena(arena)
            for name,obj in self.objects_dict.items():
                a=self.task_spec.layout['tile_yaw_rad'] if name=='incoming' else self.task_spec.layout['row_yaw_rad']
                obj.rotation=(a,a)

        def _check_success(self):
            # The instantaneous BDDL target predicate is retained as telemetry;
            # task completion additionally requires actual release and stability.
            return bool(self.physical_monitor is not None and self.physical_monitor.summary()['success'])

    class LargeMahjongTile(MahjongTile):
        asset_name = 'mahjong_tile_125'

    OBJECTS_DICT['mahjong_tile_125']=LargeMahjongTile
    OBJECTS_DICT['mahjong_tile']=MahjongTile
    REGION_SAMPLERS['libero_mahjong_manipulation']={'table':PointTableSampler}
    TASK_MAPPING['libero_mahjong_manipulation']=Libero_Mahjong_Manipulation


def make_native_task(task_id, seed, layout=None, camera_height=256, camera_width=256, tile_scale=1.0):
    """Return native OffScreenRenderEnv and spec; caller must reset before use.

    Actions and camera arrays are untouched. Parent OpenPI client owns exactly
    one image flip/resize and the published 8-state observation transformation.
    """
    register_native_task()
    from libero.libero.envs import OffScreenRenderEnv
    from physical_events import PhysicalEventMonitor
    spec=make_task_spec(task_id,seed,layout)
    if tile_scale == 1.25:
        spec.criteria.update(tile_category='mahjong_tile_125', tile_half_size_xyz_m=[v*tile_scale for v in CRITERIA['tile_half_size_xyz_m']],
                             tile_height_m=.050, tile_mass_kg=.035*tile_scale**3)
    elif tile_scale != 1.0:
        raise ValueError('Unsupported tile scale')
    import zlib
    body=task_bddl(spec); key='%08x' % (zlib.crc32(body.encode()) & 0xffffffff)
    path=RUNTIME/'generated_tasks'/('%s_%s.bddl'%(task_id,key))
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text()!=body: raise RuntimeError('BDDL receipt collision')
    if not path.exists(): path.write_text(body)
    spec.bddl_path=str(path)

    class NativeMahjongEnv(OffScreenRenderEnv):
        def reset(self):
            self.env.physical_monitor=None
            obs=super().reset()
            self.physical_monitor=PhysicalEventMonitor(self,spec)
            self.env.physical_monitor=self.physical_monitor
            self.physical_monitor.attach()
            return obs

        def step(self,action):
            self.physical_monitor.action=np.asarray(action,dtype=float).copy()
            return super().step(action)

    import numpy as np
    env=NativeMahjongEnv(bddl_file_name=str(path),task_spec=spec,robots=['Panda'],
                        camera_names=['agentview','robot0_eye_in_hand'],
                        camera_heights=camera_height,camera_widths=camera_width,
                        control_freq=20,initialization_noise=None)
    env.seed(seed)
    return env,spec
