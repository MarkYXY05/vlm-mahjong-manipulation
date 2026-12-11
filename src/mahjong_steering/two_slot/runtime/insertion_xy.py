"""Limit horizontal drift during a visually grounded placement and subsequent grasp attempts."""
import numpy as np

from grasp_xy import GraspCorridor, project_horizontal


class MeasuredOpening:
    """Debounce the transition with robot proprioception. It does not command the fingers."""
    def __init__(self, held_width, settings):
        self.increase = float(settings["increase_m"])
        self.samples = int(settings["consecutive_samples"])
        if self.increase <= 0 or self.samples < 1:
            raise ValueError("An opening needs a positive increase and at least one measurement")
        self.reset(held_width)

    def reset(self, held_width):
        self.held_width = float(held_width)
        self.requested = False
        self.consecutive = 0

    def observe(self, width):
        increased = width >= self.held_width + self.increase
        self.consecutive = self.consecutive + 1 if self.requested and increased else 0
        return self.consecutive >= self.samples

    def snapshot(self):
        return dict(held_width_m=self.held_width, requested=self.requested, consecutive=self.consecutive)

    def restore(self, record):
        self.held_width = float(record["held_width_m"])
        self.requested = bool(record["requested"])
        self.consecutive = int(record["consecutive"])


class InsertionGuide:
    def __init__(self, approach, gap, settings):
        self.robot = approach
        self.gap = np.asarray(gap, dtype=float)
        self.settings = settings
        self.phase = "place"
        self.regrasp = None
        self.regrasps = 0
        self.opening = None
        if "measured_opening" in settings:
            self.opening = MeasuredOpening(approach.pad_pose()[1], settings["measured_opening"])

    def action(self, proposed, observe):
        """Observe a new semantic target at a new attempt. All actions keep the five other axes."""
        pad, aperture = self.robot.pad_pose()
        threshold = self.settings["gripper_threshold"]
        active_grasp = self.phase == "regrasp" and self.regrasp.closed
        awaiting_open = self.phase in ("place", "await_open") or active_grasp
        if self.opening and awaiting_open:
            if self.opening.observe(aperture):
                self.phase = "released"
            if proposed[6] < -threshold:
                self.opening.requested = True
        if self.phase == "released" and proposed[6] > threshold:
            point = observe("regrasp")
            self.regrasp = GraspCorridor(self.robot, point, self.settings["grasp_corridor"])
            self.regrasps += 1
            self.phase = "regrasp"
            if self.opening:
                self.opening.reset(self.opening.held_width)
        if self.phase == "regrasp":
            applied, changed = self.regrasp.action(proposed)
            if self.regrasp.active:
                if self.opening is None and proposed[6] < -threshold and self.regrasp.closed:
                    self.phase = "released"
                return applied, changed, "regrasp"
            if self.regrasp.reached_low and self.regrasp.closed and pad[2]-self.regrasp.target[2]>=self.regrasp.lift_height:
                self.gap = np.asarray(observe("gap"), dtype=float)
                self.phase = "carry"
                if self.opening:
                    self.opening.reset(aperture)
            else:
                self.phase = "await_open"
        if self.phase == "carry":
            above = pad[2]-self.gap[2] >= self.settings["return_hover_clearance_m"]
            inside = np.linalg.norm(pad[:2]-self.gap[:2]) <= self.settings["return_hover_xy_m"]
            if above and inside:
                self.phase = "place"
        if self.phase == "place":
            applied, changed = project_horizontal(proposed,pad[:2],self.gap[:2],self.robot.robot.controller,
                                                  self.settings["placement_radius_m"],
                                                  self.settings["max_horizontal_command_m"])
            if self.opening is None and proposed[6] < -threshold:
                self.phase = "released"
            return applied, changed, "place"
        phase = self.phase
        if self.opening is None and proposed[6] < -threshold:
            self.phase = "released"
        return proposed.copy(), False, phase
