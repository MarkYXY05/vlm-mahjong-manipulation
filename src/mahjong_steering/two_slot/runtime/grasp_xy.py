"""Horizontal projection of a policy command during an upright, visually grounded pickup."""
import numpy as np


def project_horizontal(proposed, pad_xy, target_xy, ctrl, radius, max_step):
    """Project the next pad midpoint into a target disk in native OSC displacement units."""
    if not ctrl.use_delta:
        raise ValueError("Expected native Cartesian delta actions")
    lo, hi = np.asarray(ctrl.output_min[:2]), np.asarray(ctrl.output_max[:2])
    ilo, ihi = np.asarray(ctrl.input_min[:2]), np.asarray(ctrl.input_max[:2])
    delta = lo+(np.clip(proposed[:2],ilo,ihi)-ilo)*(hi-lo)/(ihi-ilo)
    offset = pad_xy+delta-target_xy
    distance = np.linalg.norm(offset)
    if distance <= radius:
        return proposed.copy(), False
    command = target_xy + radius*offset/distance - pad_xy
    length = np.linalg.norm(command)
    if length > max_step:
        command *= max_step/length
    applied = proposed.copy()
    applied[:2] = ilo+(np.clip(command,lo,hi)-lo)*(ihi-ilo)/(hi-lo)
    return applied, True


class GraspCorridor:
    def __init__(self, approach, target_top, settings):
        self.approach=approach
        self.target=np.asarray(target_top,dtype=float)
        self.radius=settings['radius_m']
        self.limit=settings['max_horizontal_command_m']
        self.steps_limit=settings['max_active_control_steps']
        self.low_band=settings['near_top_m']
        self.lift_height=settings['exit_height_above_top_m']
        self.steps=0
        self.reached_low=False
        self.closed=False
        self.active=True
        self.changed=0

    def action(self, proposed):
        pad,_=self.approach.pad_pose()
        relative_z=pad[2]-self.target[2]
        if self.reached_low and self.closed and relative_z>=self.lift_height:
            self.active=False
        if self.steps>=self.steps_limit:
            self.active=False
        if not self.active:
            return proposed.copy(),False
        self.reached_low |= bool(relative_z<=self.low_band)
        self.closed |= bool(proposed[6]>.5)
        self.steps+=1
        applied,changed=project_horizontal(proposed,pad[:2],self.target[:2],self.approach.robot.controller,
                                           self.radius,self.limit)
        self.changed+=int(changed)
        return applied,changed
