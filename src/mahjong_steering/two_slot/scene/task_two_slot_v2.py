"""One native tabletop with two unmarked slots; task selection never changes reset geometry."""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import zlib

HERE = Path(__file__).resolve().parent
TASK_ID = 'mahjong_two_slot_markerless_v2'
OBJECT_NAMES = ('incoming', 'a_left', 'a_right', 'b_left', 'b_right')
PROTECTED_NAMES = OBJECT_NAMES[1:]
# Numeric physics / success criteria are copied unchanged from the regular v1 collector.
CRITERIA = json.loads((HERE / 'v1_criteria.json').read_text())


@dataclass
class TaskSpec:
    task_id: str
    seed: int
    language: str
    target_xy: list
    layout: dict
    object_names: tuple
    protected_names: tuple
    criteria: dict
    chosen_slot: str
    slots: dict
    selected_neighbors: tuple
    active_mask: tuple = (False, True, True, True, True)
    bddl_path: str = ''

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        for name in ('object_names', 'protected_names', 'selected_neighbors', 'active_mask'):
            value[name] = tuple(value[name])
        return cls(**value)


def make_entry(family, seed, slot, split='development', scene_profile=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', family):
        raise ValueError('Use one explicit family ID, not a filesystem path')
    if type(seed) is not int or seed < 0 or slot not in ('a', 'b'):
        raise ValueError('Expected nonnegative seed and slot a/b')
    if split not in ('development', 'train', 'validation'):
        raise ValueError('This implementation pilot does not enroll sealed test families')
    r = random.Random(seed)
    incoming = [r.uniform(-.145, -.100), r.uniform(-.035, .035)]
    incoming_yaw = math.radians(r.uniform(-10, 10))
    midpoint_y = r.uniform(-.012, .012)
    separation = r.uniform(.260, .300)
    center_x = r.uniform(-.005, .035)
    narrow_slot = 'a' if r.randrange(2) == 0 else 'b'
    slots = {}
    for key, sign in (('a', 1), ('b', -1)):
        yaw = math.radians(r.uniform(-7, 7))
        clear = r.uniform(.052, .058) if key == narrow_slot else r.uniform(.067, .080)
        slots[key] = dict(center_xy=[center_x + r.uniform(-.008, .008), midpoint_y + sign * separation / 2],
                          row_yaw_rad=yaw, row_axis_xy=[math.sin(yaw), -math.cos(yaw)],
                          neighbor_center_distance_m=clear + .030, nominal_clear_gap_m=clear,
                          clearance_band='52_to_58_mm' if key == narrow_slot else '67_to_80_mm',
                          neighbors=[key + '_left', key + '_right'])
    layout = dict(layout_id=family, incoming_xy=incoming, tile_yaw_rad=incoming_yaw,
                  slots=slots, slot_center_separation_y_m=separation,
                  naming='a is fixed-display left cluster; *_left precedes *_right in display x',
                  visual_marker=False)
    if scene_profile is not None:
        original_profile = scene_profile
        sweep = re.fullmatch(r'(ordinary|near_fit_staggered)_right(34|44|56)', scene_profile)
        if sweep:
            scene_profile = sweep.group(1)
        if scene_profile not in ('ordinary', 'near_fit', 'near_fit_obstacle',
                                 'near_fit_staggered', 'transition_staggered'):
            raise ValueError('Unrecognized first-contact scene profile')
        layout['scene_profile'] = original_profile
        if scene_profile.startswith('near_fit'):
            for description in slots.values():
                clearance = r.uniform(.0315, .0350)
                description.update(nominal_clear_gap_m=clearance,
                                   neighbor_center_distance_m=.030 + clearance,
                                   clearance_band='31.5_to_35_mm')
        if scene_profile.endswith('_staggered'):
            # Shift neighbours in opposite directions along the normal to the row.
            # The slot centre and the along-row clearance stay fixed.
            for description in slots.values():
                description['normal_stagger_m'] = r.choice((-1, 1)) * r.uniform(.004, .007)
                if scene_profile == 'transition_staggered':
                    clearance = r.uniform(.038, .046)
                    description.update(nominal_clear_gap_m=clearance,
                                       neighbor_center_distance_m=.030 + clearance,
                                       clearance_band='38_to_46_mm')
        if scene_profile == 'near_fit_obstacle':
            key = r.choice(('a', 'b'))
            target = slots[key]['center_xy']
            dx, dy = incoming[0] - target[0], incoming[1] - target[1]
            length = math.hypot(dx, dy)
            offset = r.uniform(.040, .048)
            layout['obstacle'] = dict(name='aisle_box', approach_to=key,
                                      xy=[target[0] + offset*dx/length, target[1] + offset*dy/length],
                                      height_m=.084, width_m=.018, depth_m=.018)
        if sweep:
            width_mm = int(sweep.group(2))
            slots['b'].update(nominal_clear_gap_m=width_mm / 1000,
                              neighbor_center_distance_m=.030 + width_mm / 1000,
                              clearance_band=f'right_{width_mm}_mm')
    direction = 'left' if slot == 'a' else 'right'
    language = ('Place the loose mahjong tile upright in the gap between the pair of standing tiles '
                'on the %s side of the fixed camera view. Keep all four standing tiles upright.' % direction)
    return dict(task_id=TASK_ID, task_version='two_slot_v2', gate=3, layout_id=family, family_id=family,
                seed=seed, split=split, chosen_slot=slot, language=language, layout=layout, tile_scale=1.0)


def make_task_spec(entry):
    if entry.get('task_id', TASK_ID) != TASK_ID or entry.get('tile_scale', 1.0) != 1.0:
        raise ValueError('Only original 40x30x20 mm tiles are supported')
    family = entry.get('family_id', entry['layout_id'])
    profile = entry.get('layout', {}).get('scene_profile')
    expected = make_entry(family, entry['seed'], entry['chosen_slot'], entry.get('split', 'development'), profile)
    supplied = entry.get('layout', expected['layout'])
    if supplied != expected['layout']:
        # Transcendental functions can round differently in Darwin and Linux.
        # Compare just their derived coordinates with tolerance; use the saved layout.
        normalized = json.loads(json.dumps(supplied))
        def match_pair(given, reference, key):
            values=given.get(key, [])
            if len(values)==2 and all(math.isclose(a,b,rel_tol=0.,abs_tol=1e-12)
                                      for a,b in zip(values,reference[key])):
                given[key]=reference[key]
        if 'obstacle' in normalized and 'obstacle' in expected['layout']:
            match_pair(normalized['obstacle'],expected['layout']['obstacle'],'xy')
        for key, slot_data in normalized.get('slots',{}).items():
            if key in expected['layout']['slots']:
                match_pair(slot_data,expected['layout']['slots'][key],'row_axis_xy')
        if normalized != expected['layout']:
            raise ValueError('Supplied geometry differs from this family seed')
        expected['layout'] = supplied
    if entry.get('language', expected['language']) != expected['language']:
        raise ValueError('Use the explicit selected-slot instruction for this pilot')
    slots = expected['layout']['slots']; slot = expected['chosen_slot']
    spec = TaskSpec(TASK_ID, expected['seed'], expected['language'], list(slots[slot]['center_xy']),
                    expected['layout'], OBJECT_NAMES, PROTECTED_NAMES,
                    json.loads(json.dumps(CRITERIA)), slot, slots, tuple(slots[slot]['neighbors']))
    if spec.layout.get('obstacle'):
        check_box_clearance(spec)
    return spec


def initial_positions(spec):
    positions = {'incoming': list(spec.layout['incoming_xy'])}
    for slot in spec.slots.values():
        for name, sign in zip(slot['neighbors'], (-1, 1)):
            positions[name] = [slot['center_xy'][i] + sign * slot['neighbor_center_distance_m'] / 2 * slot['row_axis_xy'][i]
                               for i in range(2)]
            if 'normal_stagger_m' in slot:
                axis = slot['row_axis_xy']
                for i, component in enumerate((-axis[1], axis[0])):
                    positions[name][i] += sign * slot['normal_stagger_m'] * component
    for name, position in spec.layout.get('background_tiles', {}).items():
        positions[name] = list(position)
    if spec.layout.get('obstacle'):
        positions['aisle_box'] = spec.layout['obstacle']['xy']
    return positions


def check_box_clearance(spec):
    """The registered upright rectangles must be disjoint at either extreme of reset jitter."""
    positions = initial_positions(spec)
    box = positions['aisle_box']
    for name in OBJECT_NAMES:
        xy = positions[name]
        yaw = spec.layout['tile_yaw_rad'] if name=='incoming' else spec.slots[name[0]]['row_yaw_rad']
        c, s = math.cos(yaw), math.sin(yaw)
        gaps = []
        for x, y in ((1.,0.),(0.,1.),(c,s),(-s,c)):
            distance = abs(x*(xy[0]-box[0]) + y*(xy[1]-box[1]))
            tile_radius = .010*abs(x*c+y*s) + .015*abs(-x*s+y*c)
            gaps.append(distance - tile_radius - .009*(abs(x)+abs(y)))
        if max(gaps) <= .000005:
            raise ValueError('Registered obstacle intersects the reset footprint of '+name)


def task_bddl(spec):
    regions = []
    for name, (x, y) in initial_positions(spec).items():
        regions.append('    (%s_start (:target main_table) (:ranges ((%.9f %.9f %.9f %.9f))) (:rgba (0 0 0 0)))' %
                       (name, x - 1e-6, y - 1e-6, x + 1e-6, y + 1e-6))
    hx, hy = spec.criteria['target_half_size_xy_m']
    for key, slot in spec.slots.items():
        x, y = slot['center_xy']
        regions.append('    (slot_%s_region (:target main_table) (:ranges ((%.9f %.9f %.9f %.9f))) (:rgba (0 0 0 0)))' %
                       (key, x - hx, y - hy, x + hx, y + hy))
    init = '\n'.join('    (On %s main_table_%s_start)' % (name, name) for name in initial_positions(spec))
    names = list(OBJECT_NAMES) + list(spec.layout.get('background_tiles', {}))
    objects = ' '.join(names) + ' - mahjong_two_slot_tile'
    if spec.layout.get('obstacle'):
        objects += '\n    aisle_box - mahjong_aisle_box'
    return '''(define (problem LIBERO_Mahjong_Two_Slot_V2)
  (:domain robosuite)
  (:language %s)
  (:regions
%s
  )
  (:fixtures main_table - table)
  (:objects %s)
  (:obj_of_interest incoming)
  (:init
%s
  )
  (:goal (And (On incoming main_table_slot_%s_region)))
)\n''' % (spec.language.rstrip('.'), '\n'.join(regions), objects, init, spec.chosen_slot)


def register_native_task():
    import numpy as np
    from robosuite.models.objects import MujocoXMLObject
    from libero.libero.envs.base_object import OBJECTS_DICT
    from libero.libero.envs.bddl_base_domain import TASK_MAPPING
    from libero.libero.envs.problems import libero_tabletop_manipulation
    from libero.libero.envs.regions import REGION_SAMPLERS
    from libero.libero.envs.regions.workspace_region_sampler import TableRegionSampler
    key = 'libero_mahjong_two_slot_v2'
    if key in TASK_MAPPING:
        return

    class MahjongTile(MujocoXMLObject):
        def __init__(self, name, joints=None):
            super().__init__(str(HERE / 'assets/mahjong_tile_neutral.xml'), name=name,
                             joints=[dict(type='free', damping=.0005)] if joints is None else joints,
                             obj_type='all', duplicate_collision_geoms=False)
            self.category_name = 'mahjong_two_slot_tile'; self.rotation = (0., 0.); self.rotation_axis = 'z'
            self.object_properties = {'vis_site_names': {}}

    class AisleBox(MujocoXMLObject):
        def __init__(self, name, joints=None):
            super().__init__(str(HERE / 'assets/aisle_box.xml'), name=name,
                             joints=[dict(type='free', damping=.0005)] if joints is None else joints,
                             obj_type='all', duplicate_collision_geoms=False)
            self.category_name = 'mahjong_aisle_box'
            self.rotation = (0., 0.)
            self.rotation_axis = 'z'
            self.object_properties = {'vis_site_names': {}}

    class PointTableSampler(TableRegionSampler):
        def __init__(self, *args, **kwargs):
            kwargs['ensure_object_boundary_in_range'] = False
            super().__init__(*args, **kwargs)

        def _sample_quat(self):
            angle = float(np.random.uniform(min(self.rotation), max(self.rotation)))
            return np.array([np.cos(angle / 2), 0., 0., np.sin(angle / 2)])

        def sample(self, fixtures=None, reference=None, on_top=True):
            # LIBERO's circular bounding radii overlap for some disjoint rectangular
            # footprints. Only the box/tile pairs checked above use exact geometry.
            if not fixtures:
                return super().sample(fixtures,reference,on_top)
            names = {o.name for o in self.mujoco_objects}
            exclusions = set(OBJECT_NAMES) if names=={'aisle_box'} else {'aisle_box'} if names.issubset(OBJECT_NAMES) else set()
            if not exclusions.intersection(fixtures):
                return super().sample(fixtures,reference,on_top)
            retained = {name:item for name,item in fixtures.items() if name not in exclusions}
            placed = super().sample(retained,reference,on_top)
            return dict(fixtures, **placed)

    class Libero_Mahjong_Two_Slot_V2(TASK_MAPPING['libero_tabletop_manipulation']):
        def __init__(self, *args, task_spec=None, **kwargs):
            self.task_spec = task_spec; self.physical_monitor = None
            super().__init__(*args, **kwargs)

        def _load_objects_in_arena(self, arena):
            super()._load_objects_in_arena(arena)
            for name, obj in self.objects_dict.items():
                if name == 'aisle_box':
                    continue
                yaw = self.task_spec.layout['tile_yaw_rad'] if name == 'incoming' else self.task_spec.slots[name[0]]['row_yaw_rad']
                obj.rotation = (yaw, yaw)

        def _check_success(self):
            return bool(self.physical_monitor is not None and self.physical_monitor.summary()['success'])

    OBJECTS_DICT['mahjong_two_slot_tile'] = MahjongTile
    OBJECTS_DICT['mahjong_aisle_box'] = AisleBox
    REGION_SAMPLERS[key] = {'table': PointTableSampler}
    TASK_MAPPING[key] = Libero_Mahjong_Two_Slot_V2


def make_native_task(entry, camera_height=256, camera_width=256, *, task_spec=None, bddl_text=None):
    import numpy as np
    from physical_two_slot_v2 import PhysicalEventMonitor
    register_native_task()
    from libero.libero.envs import OffScreenRenderEnv
    spec = make_task_spec(entry) if task_spec is None else task_spec
    body = task_bddl(spec) if bddl_text is None else bddl_text
    directory = Path(os.environ.get('TWO_SLOT_V2_CACHE', str(HERE / 'generated_tasks')))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ('two_slot_%08x.bddl' % zlib.crc32(body.encode()))
    if path.exists() and path.read_text() != body:
        raise RuntimeError('BDDL receipt collision')
    if not path.exists():
        path.write_text(body)
    spec.bddl_path = str(path)

    class NativeEnv(OffScreenRenderEnv):
        def reset(self):
            self.env.physical_monitor = None
            obs = super().reset()
            self.physical_monitor = PhysicalEventMonitor(self, spec)
            self.env.physical_monitor = self.physical_monitor
            self.physical_monitor.attach()
            return obs

        def step(self, action):
            self.physical_monitor.action = np.asarray(action, dtype=float).copy()
            return super().step(action)

    env = NativeEnv(bddl_file_name=str(path), task_spec=spec, robots=['Panda'],
                    camera_names=['agentview', 'robot0_eye_in_hand'], camera_heights=camera_height,
                    camera_widths=camera_width, control_freq=20, initialization_noise=None)
    env.seed(spec.seed)
    return env, spec


def setup(entry):
    """Drop-in replacement for gate_runner.setup for this v2 task only."""
    import numpy as np
    np.random.seed(entry['seed'])
    env, spec = make_native_task(entry)
    obs = env.reset()
    return env, obs, env.physical_monitor, spec.as_dict()
