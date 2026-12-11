"""Calibrated image pointing and open-gripper approach for an upright tabletop object."""
from dataclasses import dataclass
import json
from pathlib import Path
import time
import uuid

import numpy as np
from PIL import Image


POINT_QUESTION = (
    "This is the fixed camera view of a robot table. Identify the single loose upright mahjong tile. "
    "Point to the center of its small horizontal TOP face, where the vertical centerline meets the top. "
    "Use the unmarked full image, with origin at the top-left. Return only JSON in the form "
    '{"visible":true,"u":NUMBER,"v":NUMBER}. Coordinates are pixel centers on the displayed 768 by 768 '
    'image, increasing right and down. If the top cannot be located reliably, return {"visible":false}.'
)


class PointUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class ApproachConfig:
    clearance_m: float = .050
    position_tolerance_m: float = .004
    min_open_pad_separation_m: float = .070
    max_command_translation_m: float = .012
    dwell_steps: int = 3
    max_steps: int = 140
    workspace_half_extent_m: float = .32


def display_rgb(observation):
    rgb = np.asarray(observation["agentview_image"])
    if rgb.shape != (256,256,3) or rgb.dtype != np.uint8:
        raise ValueError("Expected native 256 by 256 agentview RGB")
    return np.ascontiguousarray(rgb[::-1,::-1])


def camera_calibration(env):
    sim = env.sim
    camera = sim.model.camera_name2id("agentview")
    robot = env.robots[0]
    base = sim.model.body_name2id(robot.robot_model.root_body)
    return dict(camera_xyz=sim.data.cam_xpos[camera].copy().tolist(),
                camera_to_world=sim.data.cam_xmat[camera].reshape(3,3).copy().tolist(),
                vertical_fov_deg=float(sim.model.cam_fovy[camera]), image_hw=[256,256],
                base_xyz=sim.data.body_xpos[base].copy().tolist(),
                base_to_world=sim.data.body_xmat[base].reshape(3,3).copy().tolist(),
                table_xyz=np.asarray(env.env.table_offset).copy().tolist(),
                transform="reverse native rows and columns once, then resize full image 256 to 768")


def pixel_at_top(point, calibration, height_m, cfg):
    if point.get("visible") is not True:
        raise PointUnavailable("abstained")
    if any(type(point.get(axis)) not in (int,float) for axis in ("u","v")):
        raise PointUnavailable("invalid_pixel")
    uv = np.asarray([point["u"],point["v"]],float)
    if not np.isfinite(uv).all() or (uv < 0).any() or (uv > 767).any():
        raise PointUnavailable("pixel_outside_image")
    h,w = calibration["image_hw"]
    u,v = (uv+.5)*np.array([w,h])/768.-.5
    f = .5*h/np.tan(np.deg2rad(calibration["vertical_fov_deg"])/2)
    ray = np.asarray(calibration["camera_to_world"]) @ np.array([((w-1)/2-u)/f, ((h-1)/2-v)/f, -1.])
    origin = np.asarray(calibration["camera_xyz"])
    table = np.array(calibration["table_xyz"])
    if ray[2]>=-1e-8:
        raise PointUnavailable("ray_misses_table")
    distance = (table[2]+height_m-origin[2])/ray[2]
    target = origin+distance*ray
    if distance<=0 or np.any(np.abs(target[:2]-table[:2])>cfg.workspace_half_extent_m):
        raise PointUnavailable("outside_reachable_table_region")
    return target


def to_robot_base(world, calibration):
    return np.asarray(calibration["base_to_world"]).T @ (np.asarray(world)-calibration["base_xyz"])


def current_session_point(observation, inbox, evidence, timeout=1500, question=POINT_QUESTION):
    """The observer receives only the current RGB and the fixed question under an opaque ID."""
    token = uuid.uuid4().hex
    request_dir = Path(inbox)/token
    request_dir.mkdir(parents=True)
    picture = Image.fromarray(display_rgb(observation))
    picture.save(evidence/"point_native_display.png")
    Image.fromarray(observation["agentview_image"]).save(evidence/"point_native_raw.png")
    enlarged = picture.resize((768,768), Image.Resampling.NEAREST if hasattr(Image,"Resampling") else Image.NEAREST)
    enlarged.save(request_dir/"image.png")
    enlarged.save(evidence/"point_input.png")
    (evidence/"point_request.json").write_text(json.dumps(dict(id=token,prompt=question,
        provider="current Codex multimodal session",model_id_disclosed=False),indent=2))
    (request_dir/"question.txt").write_text(question)
    deadline=time.monotonic()+timeout
    reply=request_dir/"response.json"
    while not reply.is_file() and time.monotonic()<deadline:
        time.sleep(.5)
    if not reply.is_file():
        raise PointUnavailable("observer_timeout")
    raw=reply.read_text()
    (evidence/"point_response_raw.json").write_text(raw)
    try:
        answer=json.loads(raw)
    except ValueError as err:
        raise PointUnavailable("malformed_response") from err
    if not isinstance(answer,dict):
        raise PointUnavailable("malformed_response")
    return answer


class RobotApproach:
    """Uses only the robot pads, the active controller and a caller-provided target."""
    def __init__(self, robot, sim, top_world, cfg):
        self.robot=robot
        self.sim=sim
        self.cfg=cfg
        self.top=np.asarray(top_world,dtype=float)
        if self.top.shape!=(3,) or not np.isfinite(self.top).all():
            raise ValueError("Invalid estimated top position")
        pad_geoms=robot.gripper.important_geoms
        self.pads=[[sim.model.geom_name2id(n) for n in pad_geoms[k]] for k in ("left_fingerpad","right_fingerpad")]
        self.hover=self.top+np.array([0.,0.,cfg.clearance_m])
        start,_=self.pad_pose()
        self.travel_z=max(float(start[2]),float(self.hover[2]))
        self.raise_target=np.array([start[0],start[1],self.travel_z])
        self.translate_target=np.array([self.hover[0],self.hover[1],self.travel_z])
        self.phase="raise"
        self.qualified=0
        self.ready=False

    def pad_pose(self):
        pads=np.array([self.sim.data.geom_xpos[ids].mean(axis=0) for ids in self.pads])
        return pads.mean(axis=0),float(np.linalg.norm(pads[0]-pads[1]))

    def command(self):
        pos,gap=self.pad_pose()
        tol=self.cfg.position_tolerance_m
        if self.phase=="raise" and pos[2]>=self.travel_z-tol and gap>=self.cfg.min_open_pad_separation_m:
            self.phase="translate"
        if self.phase=="translate" and np.linalg.norm(pos-self.translate_target)<=tol:
            self.phase="hover"
        target={"raise":self.raise_target,"translate":self.translate_target,"hover":self.hover}[self.phase]
        delta=target-pos
        self.qualified=self.qualified+1 if self.phase=="hover" and np.linalg.norm(delta)<=tol and gap>=self.cfg.min_open_pad_separation_m else 0
        if self.qualified>=self.cfg.dwell_steps:
            self.ready=True
            return None
        norm=float(np.linalg.norm(delta))
        if norm>self.cfg.max_command_translation_m:
            delta*=self.cfg.max_command_translation_m/norm
        ctrl=self.robot.controller
        if not ctrl.use_delta:
            raise ValueError("Requires Cartesian OSC delta control")
        lo,hi=np.asarray(ctrl.output_min)[:3],np.asarray(ctrl.output_max)[:3]
        ilo,ihi=np.asarray(ctrl.input_min)[:3],np.asarray(ctrl.input_max)[:3]
        xyz=ilo+(np.clip(delta,lo,hi)-lo)*(ihi-ilo)/(hi-lo)
        return np.r_[xyz,np.zeros(3),-1.]
