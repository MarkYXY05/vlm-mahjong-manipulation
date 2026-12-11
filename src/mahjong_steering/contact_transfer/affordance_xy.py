"""Shared visual-contact XY targets; no object poses, simulator steps, or model fitting.

Pixels are from ONE full native image, reversed in both axes and resized to 768.
The VLM contract calls a non-null contact a visible horizontal TOP point. An
explicit target_point is the final TOP point; otherwise direction.du/dv is its
pixel displacement. Both points use the same observation and camera.

Alignment -> translation uses robot-only proximity, measured finger opening and
the policy's grip request. It is a control heuristic, not a true grasp label.
Translation keeps the original world destination across same-edge refreshes.
All methods share that target; only XY may change. The learned arms call the
original eight-input ResidualPolicy.apply without geometric postprocessing.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


class ProjectionError(ValueError):
    """The visual point cannot be used without guessing missing information."""


def _vector(value, length, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (length,) or not np.isfinite(a).all():
        raise ValueError('Expected finite '+name)
    return a


def project_top(point, calibration, table_z, height_m=.040, workspace_half_extent_m=.32):
    """Intersect a displayed pixel ray with the known 40 mm top plane in world SI."""
    try:
        if not isinstance(point, dict) or point.get('visible') is False or point.get('occluded') is True:
            raise ProjectionError('contact_not_visible')
        if point.get('surface', 'top') not in ('top', 'top_center', 'top_plane'):
            raise ProjectionError('contact_not_on_top')
        if any(type(point.get(k)) not in (int, float) for k in ('u', 'v')):
            raise ProjectionError('invalid_pixel')
        uv = _vector([point['u'], point['v']], 2, 'pixel')
        if np.any(uv < 0) or np.any(uv > 767):
            raise ProjectionError('pixel_outside_display')
        h, w = _vector(calibration['image_hw'], 2, 'image size')
        if min(h, w) <= 1:
            raise ProjectionError('invalid_native_image_size')
        origin = _vector(calibration['camera_xyz'], 3, 'camera origin')
        rotation = np.asarray(calibration['camera_to_world'], dtype=float)
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all() or
                not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or
                not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
            raise ProjectionError('invalid_camera_rotation')
        if 'intrinsic_matrix' in calibration:
            k = np.asarray(calibration['intrinsic_matrix'], dtype=float)
            if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or
                    k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or
                    abs(k[1, 0]) > 1e-12):
                raise ProjectionError('invalid_camera_intrinsics')
        else:
            fov = float(calibration['vertical_fov_deg'])
            if not np.isfinite(fov) or not 0 < fov < 180:
                raise ProjectionError('invalid_camera_fov')
            f = .5*h/np.tan(np.deg2rad(fov)/2)
            k = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]])
        displayed_native = (uv+.5)*np.array([w, h])/768.-.5
        native = np.array([w-1, h-1])-displayed_native
        ray_camera = np.linalg.solve(k, np.r_[native, 1.])
        ray_camera[2] = -1.  # MuJoCo camera looks along local -Z.
        ray = rotation @ ray_camera
        z = float(table_z)+float(height_m)
        if not np.isfinite(z) or ray[2] >= -1e-8:
            raise ProjectionError('ray_misses_top_plane')
        distance = (z-origin[2])/ray[2]
        target = origin+distance*ray
        table = _vector(calibration['table_xyz'], 3, 'table origin')
        if distance <= 0 or np.any(np.abs(target[:2]-table[:2]) > workspace_half_extent_m):
            raise ProjectionError('outside_reachable_table_region')
        return target
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        if isinstance(error, ProjectionError):
            raise
        raise ProjectionError(str(error)) from error


def camera_pair(env):
    """Read current fixed/wrist calibration without stepping/forwarding/rendering.

    Call while the corresponding two native RGB observations are current. The
    caller archives this return value alongside the VLM request, before motion.
    """
    raw = env
    for _ in range(8):
        if all(hasattr(raw, k) for k in ('camera_names', 'camera_heights', 'camera_widths', 'table_offset')):
            break
        child = getattr(raw, 'env', None)
        if child is None or child is raw:
            raise ValueError('Native camera dimensions/table calibration unavailable')
        raw = child
    names = list(raw.camera_names)
    sim = env.sim
    result = {}
    for view, name in (('fixed', 'agentview'), ('wrist', 'robot0_eye_in_hand')):
        index = names.index(name)
        def dimension(value):
            return int(value if np.isscalar(value) else value[index])
        h, w = dimension(raw.camera_heights), dimension(raw.camera_widths)
        cid = sim.model.camera_name2id(name)
        result[view] = dict(camera_name=name,
            camera_xyz=np.asarray(sim.data.cam_xpos[cid]).copy().tolist(),
            camera_to_world=np.asarray(sim.data.cam_xmat[cid]).reshape(3, 3).copy().tolist(),
            vertical_fov_deg=float(sim.model.cam_fovy[cid]), image_hw=[h, w],
            table_xyz=np.asarray(raw.table_offset).copy().tolist(), time_s=float(sim.data.time),
            transform='reverse native rows and columns once, resize full image to 768x768')
    return result


def _original_module(name, relative):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise  # Do not conceal a missing dependency inside the real module.
    path = Path(__file__).resolve().parents[1]/relative
    if not path.is_file():
        raise ImportError('Put original '+name+' on PYTHONPATH; local fallback missing: '+str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def residual_api():
    return _original_module('residual_motion_correction', 'residual_motion_correction/residual_motion_correction.py')


def geometric_projection(proposed, pad_xy, target_xy, controller, radius=.002, max_step=.012):
    """Original generic corridor, followed by a *residual* cap in ContactGuide."""
    lo, hi, outlo, outhi = residual_api().controller_arrays(controller)
    ctrl = SimpleNamespace(use_delta=True, input_min=lo, input_max=hi,
                           output_min=outlo, output_max=outhi)
    module = _original_module('grasp_xy', 'two_slot/runtime/grasp_xy.py')
    return module.project_horizontal(proposed, pad_xy, target_xy, ctrl, radius, max_step)


@dataclass(frozen=True)
class GuideConfig:
    max_correction_m: float = .025
    target_radius_m: float = .002
    geometric_max_command_m: float = .012  # Original controller, not the residual cap.
    near_xy_m: float = .008
    near_top_m: float = .012
    closing_contraction_m: float = .006
    closed_width_m: float = .045
    opening_increase_m: float = .006
    opening_consecutive: int = 2
    occlusion_hold_s: float = 2.
    workspace_half_extent_m: float = .32


class ContactGuide:
    def __init__(self, config=None):
        self.config = GuideConfig() if config is None else config
        self.edge_id = None
        self.stage = None
        self.phase = 'inactive'
        self.contact_world_m = None
        self.destination_world_m = None
        self.contact_source = None
        self.destination_source = None
        self.last_valid_time_s = None
        self.answer_valid = False
        self.invalid_reason = 'no_visual_contact'
        self.translation_offset_xy = None
        self.max_width_m = None
        self.held_min_width_m = None
        self.opening_count = 0
        self.previous_pad_world_m = None
        self.previous_time_s = None

    def snapshot(self):
        """In-memory branch state, independent of environment and policy objects."""
        return deepcopy(self.__dict__)

    def restore(self, state):
        if set(state) != set(self.__dict__) or not isinstance(state.get('config'), GuideConfig):
            raise ValueError('Unexpected ContactGuide snapshot')
        self.__dict__.update(deepcopy(state))

    def _cached(self, now):
        return bool(not self.answer_valid and self.contact_world_m is not None and
                    self.last_valid_time_s is not None and
                    0 <= now-self.last_valid_time_s <= self.config.occlusion_hold_s)

    def update_answer(self, answer, cameras, table_z, observation_time_s):
        now = float(observation_time_s)
        if not np.isfinite(now):
            raise ValueError('Invalid observation time')
        stage = answer.get('stage')
        targets = answer.get('target_instances', [])
        edge = targets[0] if isinstance(targets, list) and len(targets) == 1 else None
        same_edge = edge is not None and edge == self.edge_id
        same_objective = same_edge and stage == self.stage
        new_edge = not same_edge
        if not same_objective:
            self.edge_id, self.stage = edge, stage
            self.phase = 'align'
            self.contact_world_m = self.destination_world_m = None
            self.contact_source = self.destination_source = None
            self.translation_offset_xy = None
            self.max_width_m = self.held_min_width_m = None
            self.opening_count = 0
            self.last_valid_time_s = None
        if stage in ('withdraw', 'done', 'inspect', 'released'):
            self.phase = 'released'
            self.answer_valid = False
            self.invalid_reason = 'visual_exit_stage'
            return dict(accepted=True, valid=False, new_edge=new_edge, needs_preposition=False,
                        preserved_motion_goal=False, using_cached_target=False, reason=self.invalid_reason)
        preserved = same_objective and self.destination_world_m is not None and not answer.get('retarget', False)
        try:
            if edge is None or edge not in answer.get('allowed_move', []):
                raise ProjectionError('exactly_one_allowed_edge_required')
            contact = answer.get('contact')
            if not isinstance(contact, dict):
                raise ProjectionError('contact_not_visible')
            view = contact.get('view')
            if view not in ('fixed', 'wrist') or view not in cameras:
                raise ProjectionError('contact_camera_missing')
            calibration = cameras[view]
            if abs(float(calibration['time_s'])-now) > 1e-6:
                raise ProjectionError('camera_not_at_observation_time')
            top = project_top(contact, calibration, table_z,
                              workspace_half_extent_m=self.config.workspace_half_extent_m)
            end = answer.get('target_point')
            source = 'explicit_target_point'
            if end is None:
                direction = answer.get('direction')
                if not isinstance(direction, dict):
                    raise ProjectionError('visual_direction_missing')
                delta = _vector([direction.get('du'), direction.get('dv')], 2, 'direction')
                if np.linalg.norm(delta) < 1e-9:
                    raise ProjectionError('visual_direction_zero')
                end = dict(view=view, u=float(contact['u']+delta[0]), v=float(contact['v']+delta[1]))
                source = 'direction_arrow_endpoint'
            if not isinstance(end, dict) or end.get('view', view) != view:
                raise ProjectionError('destination_must_use_contact_camera')
            destination = project_top(end, calibration, table_z,
                                      workspace_half_extent_m=self.config.workspace_half_extent_m)
            self.contact_world_m = top.copy()
            self.contact_source = dict(view=view, pixel=deepcopy(contact), observation_time_s=now)
            if not preserved:
                self.destination_world_m = destination.copy()
                self.destination_source = dict(view=view, pixel=deepcopy(end), kind=source,
                                               observation_time_s=now)
            self.last_valid_time_s = now
            self.answer_valid, self.invalid_reason = True, None
        except (ProjectionError, ValueError, TypeError, KeyError) as error:
            self.answer_valid, self.invalid_reason = False, str(error)
        cached = self._cached(now)
        return dict(accepted=self.answer_valid, valid=self.answer_valid, new_edge=new_edge,
                    needs_preposition=bool(new_edge and self.answer_valid and answer.get('held') is False),
                    preserved_motion_goal=bool(preserved), using_cached_target=cached,
                    reason=self.invalid_reason)

    def apply(self, proposed7, *, pad_world_m, gripper_width_m, time_s, controller,
              method, policy=None, phase=None, released=False,
              external_target_world_m=None, external_active=None):
        proposed = _vector(proposed7, 7, 'native action[7]')
        pad = _vector(pad_world_m, 3, 'pad position')
        width, now = float(gripper_width_m), float(time_s)
        if not np.isfinite([width, now]).all() or width < 0:
            raise ValueError('Invalid actual opening/time')
        if self.previous_time_s is not None and now <= self.previous_time_s:
            raise ValueError('Every apply call must represent a new pre-action control step')
        if method not in ('raw', 'geometric', 'linear', 'mlp'):
            raise ValueError('Unknown XY method '+str(method))
        api = residual_api()
        api.controller_arrays(controller)
        cached = self._cached(now)
        active = self.answer_valid or cached
        target, transition = None, None
        if external_target_world_m is not None:
            target = _vector(external_target_world_m, 3, 'current visual target')
            active = True
        elif active:
            target = self.contact_world_m.copy()
            self.max_width_m = width if self.max_width_m is None else max(width, self.max_width_m)
            if self.phase == 'align':
                near = (np.linalg.norm(pad[:2]-target[:2]) <= self.config.near_xy_m and
                        abs(pad[2]-target[2]) <= self.config.near_top_m)
                closing = (width <= self.config.closed_width_m or
                           self.max_width_m-width >= self.config.closing_contraction_m)
                if near and closing and proposed[6] > .5:
                    self.phase = 'translate'
                    self.translation_offset_xy = pad[:2]-target[:2]
                    self.held_min_width_m = width
                    transition = 'near_top_and_actual_closed_or_contracting_opening'
            if self.phase == 'translate':
                self.held_min_width_m = min(width, self.held_min_width_m)
                opening = (proposed[6] < -.5 and
                           width-self.held_min_width_m >= self.config.opening_increase_m)
                self.opening_count = self.opening_count+1 if opening else 0
                if self.opening_count >= self.config.opening_consecutive:
                    self.phase = 'released'
                    transition = 'policy_open_and_measured_opening'
                else:
                    target = self.destination_world_m.copy()
                    target[:2] += self.translation_offset_xy
        exit_phase = phase in ('withdraw', 'terminal_withdraw', 'done', 'released',
                              'insert_released', 'carry', 'insert_carry', 'inspect')
        if released or exit_phase:
            self.phase = 'released'
            transition = 'caller_release_or_exit_phase'
        if self.phase == 'released' and external_target_world_m is None:
            active = False
        if external_active is False or released or exit_phase:
            active = False
        diagnostic = dict(active=bool(active), phase=self.phase, caller_phase=phase,
            edge_id=self.edge_id, transition=transition, method=method,
            target_world_m=None if target is None else target.tolist(),
            target_source='external_current_visual_guide' if external_target_world_m is not None else 'contact_guide',
            visual_answer_valid=self.answer_valid, invalid_reason=self.invalid_reason,
            using_cached_target=bool(cached and external_target_world_m is None),
            visual_age_s=None if self.last_valid_time_s is None else now-self.last_valid_time_s,
            contact_source=deepcopy(self.contact_source), destination_source=deepcopy(self.destination_source),
            geometric_projection_used=False, max_correction_m=self.config.max_correction_m,
            input_8d=None, residual=None)
        applied = proposed.copy()
        if active and target is not None:
            x = api.make_input(pad, target, proposed, now,
                               self.previous_pad_world_m, self.previous_time_s)
            diagnostic['input_8d'] = x.tolist()
            if method == 'geometric':
                geometric, changed = geometric_projection(proposed, pad[:2], target[:2], controller,
                    self.config.target_radius_m, self.config.geometric_max_command_m)
                applied, diagnostic['residual'] = api.bounded_action(proposed, geometric[:2]-proposed[:2],
                    controller, max_correction_m=self.config.max_correction_m)
                diagnostic.update(geometric_projection_used=True, geometric_requested_change=bool(changed))
            elif method in ('linear', 'mlp'):
                if policy is None or not isinstance(policy, api.ResidualPolicy):
                    raise ValueError('Use the original ResidualPolicy for a learned arm')
                width_model = policy.metadata['width']
                if policy.metadata['visual'] or (method == 'linear' and width_model != 0) or (method == 'mlp' and width_model <= 0):
                    raise ValueError('Expected the matching eight-input linear/MLP checkpoint')
                applied, diagnostic['residual'] = policy.apply(proposed, x, controller,
                    max_correction_m=self.config.max_correction_m)
        if not np.array_equal(applied[2:], proposed[2:]):
            raise AssertionError('XY guide changed a policy Z/rotation/gripper channel')
        self.previous_pad_world_m, self.previous_time_s = pad.copy(), now
        diagnostic['config'] = asdict(self.config)
        return applied, diagnostic
