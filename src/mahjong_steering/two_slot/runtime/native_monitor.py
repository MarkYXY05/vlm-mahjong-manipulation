"""Read-only physical events for LIBERO's alphabet-soup / basket task.

Instantiate after the released initial state is installed. Event thresholds are
descriptive diagnostics; they do not replace LIBERO's official success predicate.
Call after every control step, including settling. No simulator state is changed.
"""
import copy

import numpy as np


def _raw_env(env):
    raw = env
    while not hasattr(raw, 'objects_dict') and hasattr(raw, 'env'):
        raw = raw.env
    return raw


class NativePickMonitor:
    def __init__(self, env, target='alphabet_soup_1', receptacle='basket_1',
                 displacement_m=0.01, lift_m=0.02, transport_m=0.03):
        self.target = target
        self.receptacle = receptacle
        self.thresholds = dict(displacement_m=float(displacement_m),
                               lift_m=float(lift_m), transport_m=float(transport_m))
        raw = _raw_env(env)
        objects = dict(getattr(raw, 'fixtures_dict', {}))
        objects.update(raw.objects_dict)
        self.target_body = raw.sim.model.body_name2id(objects[target].root_body)
        self.basket_body = raw.sim.model.body_name2id(objects[receptacle].root_body)
        self.target_geoms = self._ids(raw, objects[target].contact_geoms)
        self.basket_geoms = self._ids(raw, objects[receptacle].contact_geoms)
        gripper = raw.robots[0].gripper
        self.pad_geoms = [self._ids(raw, gripper.important_geoms[key])
                          for key in ('left_fingerpad', 'right_fingerpad')]
        self.gripper_geoms = self._ids(raw, gripper.contact_geoms)
        self.movable_geoms = {name:self._ids(raw,obj.contact_geoms)
                              for name,obj in raw.objects_dict.items() if getattr(obj,'joints',None)}
        self.first_bilateral = {}
        if not self.target_geoms or not all(self.pad_geoms):
            raise ValueError('Native target collision geoms and both fingerpads are required')
        self.initial_xyz = None
        self.grasp_xyz = None
        self.last_time = None
        self.last_contact = False
        self.last_width = None
        self.max_lift = 0.0
        self.max_grasp_lift = 0.0
        self.max_displacement = 0.0
        self.events = {}
        self.official_snapshot = None
        self.latest = None

    @staticmethod
    def _ids(raw, names):
        if isinstance(names, str):
            names = [names]
        return set(raw.sim.model.geom_name2id(name) for name in names)

    def _event(self, name, condition, t, phase):
        if condition and name not in self.events:
            self.events[name] = dict(sim_seconds=float(t), phase=str(phase))

    def update(self, env, action, sim_time, phase='policy'):
        """Return physical measurements; ``sim_time`` is monotonic elapsed time.

        ``released`` requires a prior gripper contact, actual jaw opening, an
        opening command and loss of all target/gripper contact in this sample.
        A slip while closing, or opening after an earlier slip, is not a release.
        Events after the first official-success sample are marked post-official.
        """
        t = float(sim_time)
        if not np.isfinite(t) or t < 0 or (self.last_time is not None and t < self.last_time - 1e-9):
            raise ValueError('sim_time must be finite, nonnegative and nondecreasing')
        raw = _raw_env(env)
        data = raw.sim.data
        xyz = np.array(data.body_xpos[self.target_body], dtype=float, copy=True)
        basket_xyz = np.array(data.body_xpos[self.basket_body], dtype=float, copy=True)
        if self.initial_xyz is None:
            self.initial_xyz = xyz.copy()
        touched = set()
        movable_touched = {name:set() for name in self.movable_geoms}
        pairs = []
        for contact in data.contact[:data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            for name,geoms in self.movable_geoms.items():
                if g1 in geoms:
                    movable_touched[name].add(g2)
                if g2 in geoms:
                    movable_touched[name].add(g1)
            if g1 in self.target_geoms or g2 in self.target_geoms:
                other = g2 if g1 in self.target_geoms else g1
                touched.add(other)
                pairs.append([g1, g2])
        pads = [bool(touched & group) for group in self.pad_geoms]
        movable_pads = {name:[bool(ids & group) for group in self.pad_geoms]
                        for name,ids in movable_touched.items()}
        current_bilateral = sorted(name for name,pad_contacts in movable_pads.items() if all(pad_contacts))
        for name in current_bilateral:
            if name not in self.first_bilateral:
                self.first_bilateral[name] = dict(sim_seconds=t,phase=str(phase))
        bilateral = all(pads)
        if bilateral and self.grasp_xyz is None:
            self.grasp_xyz = xyz.copy()
        gripper_contact = bool(touched & self.gripper_geoms)
        robot = raw.robots[0]
        joint_ids = getattr(robot, '_ref_gripper_joint_pos_indexes', None)
        qpos = np.asarray(data.qpos[joint_ids], dtype=float) if joint_ids is not None else None
        width = float(np.sum(np.abs(qpos))) if qpos is not None else None
        command = None if action is None else np.asarray(action, dtype=float).reshape(-1)
        if command is not None and (command.size != 7 or not np.isfinite(command).all()):
            raise ValueError('Expected a finite native seven-dimensional action')
        grip = None if command is None else float(command[-1])
        opening = grip is not None and grip < 0
        jaw_opened = width is not None and self.last_width is not None and width > self.last_width + 1e-5
        delta = xyz - self.initial_xyz
        displacement = float(np.linalg.norm(delta))
        lift = float(delta[2])
        grasp_delta = np.zeros(3) if self.grasp_xyz is None else xyz-self.grasp_xyz
        grasp_lift = float(grasp_delta[2])
        self.max_lift = max(self.max_lift, lift)
        self.max_grasp_lift = max(self.max_grasp_lift, grasp_lift)
        self.max_displacement = max(self.max_displacement, displacement)
        self._event('touched', gripper_contact, t, phase)
        self._event('grasped', bilateral, t, phase)
        self._event('displaced', displacement >= self.thresholds['displacement_m'], t, phase)
        self._event('lifted', bilateral and grasp_lift >= self.thresholds['lift_m'], t, phase)
        self._event('transported', bilateral and grasp_lift >= self.thresholds['lift_m'] and
                    np.linalg.norm(grasp_delta[:2]) >= self.thresholds['transport_m'], t, phase)
        self._event('released', 'grasped' in self.events and self.last_contact and
                    not gripper_contact and opening and jaw_opened, t, phase)
        self._event('lost_contact_while_closed', 'grasped' in self.events and
                    self.last_contact and not gripper_contact and grip is not None and grip >= 0, t, phase)
        self._event('basket_contact', bool(touched & self.basket_geoms), t, phase)
        self._event('receptacle_contact', bool(touched & self.basket_geoms), t, phase)
        checker = getattr(env, 'check_success', None) or raw._check_success
        official_now = bool(checker())
        self._event('official_success', official_now, t, phase)
        first_official = self.events.get('official_success', {}).get('sim_seconds')
        physical = dict(
            sim_seconds=t, phase=str(phase), target=self.target, receptacle=self.receptacle,
            target_position=xyz.tolist(), target_quaternion_wxyz=np.asarray(data.body_xquat[self.target_body]).tolist(),
            basket_position=basket_xyz.tolist(), target_displacement_m=displacement,
            receptacle_position=basket_xyz.tolist(),
            target_lift_m=lift, grasp_lift_m=grasp_lift,
            target_to_basket_xy_m=float(np.linalg.norm(xyz[:2]-basket_xyz[:2])),
            pad_contacts=pads, bilateral_contact=bilateral, gripper_contact=gripper_contact,
            basket_contact=bool(touched & self.basket_geoms), target_contact_geom_pairs=pairs,
            receptacle_contact=bool(touched & self.basket_geoms),
            movable_pad_contacts=movable_pads,current_bilateral_objects=current_bilateral,
            first_bilateral_contact_seconds={k:v['sim_seconds'] for k,v in self.first_bilateral.items()},
            ever_bilateral_contact_objects=list(self.first_bilateral),
            target_contact_geom_names=[raw.sim.model.geom_id2name(i) for i in sorted(touched)],
            gripper_qpos=None if qpos is None else qpos.tolist(), jaw_width_m=width,
            gripper_command=grip, jaw_opening_observed=bool(jaw_opened),
            official_success_now=official_now, official_success='official_success' in self.events,
            post_official=first_official is not None and t > first_official + 1e-9,
            stage_flags={name: name in self.events for name in self._flag_names()},
        )
        self.latest = physical
        self.last_time, self.last_contact, self.last_width = t, gripper_contact, width
        if official_now and self.official_snapshot is None:
            self.official_snapshot = self._summary_core()
        return copy.deepcopy(physical)

    @staticmethod
    def _flag_names():
        return ('touched', 'grasped', 'displaced', 'lifted', 'transported', 'released',
                'lost_contact_while_closed', 'basket_contact', 'receptacle_contact', 'official_success')

    def _summary_core(self):
        result = {name: name in self.events for name in self._flag_names()}
        result.update(target=self.target, receptacle=self.receptacle,
                      first_event_seconds={k: v['sim_seconds'] for k, v in self.events.items()},
                      event_phases={k: v['phase'] for k, v in self.events.items()},
                      diagnostic_thresholds=dict(self.thresholds),
                      first_bilateral_contact_seconds={k:v['sim_seconds'] for k,v in self.first_bilateral.items()},
                      first_bilateral_contact_phases={k:v['phase'] for k,v in self.first_bilateral.items()},
                      ever_bilateral_contact_objects=list(self.first_bilateral),
                      current_bilateral_objects=[] if self.latest is None else list(self.latest['current_bilateral_objects']),
                      movable_pad_contacts={} if self.latest is None else copy.deepcopy(self.latest['movable_pad_contacts']),
                      initial_target_position=None if self.initial_xyz is None else self.initial_xyz.tolist(),
                      first_grasp_target_position=None if self.grasp_xyz is None else self.grasp_xyz.tolist(),
                      max_grasp_lift_m=self.max_grasp_lift,
                      max_target_lift_m=self.max_lift, max_target_displacement_m=self.max_displacement,
                      last_sim_seconds=self.last_time, sample_rate='caller update rate')
        return result

    def summary(self):
        result = self._summary_core()
        result['at_official_success'] = copy.deepcopy(self.official_snapshot)
        result['last_sample'] = copy.deepcopy(self.latest)
        return result
