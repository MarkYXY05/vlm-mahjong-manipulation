"""Public sensor copies and bounded Cartesian actuation for the native Panda."""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


CAMERAS = {"fixed": "agentview", "wrist": "robot0_eye_in_hand"}
MAX_TRANSLATION = 0.012
MAX_ROTATION = 0.08
WORKSPACE_LOW = np.array([-.36, -.36, .003])
WORKSPACE_HIGH = np.array([.36, .36, .48])


def write_json(path, value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path = Path(path)
    tmp = path.with_name(".%s.%d.tmp" % (path.name, os.getpid()))
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=convert) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


class PublicRobot:
    def __init__(self, env):
        self.env = env
        self.sim = env.sim
        self.robot = env.robots[0]
        model = self.sim.model
        self.base = model.body_name2id(self.robot.robot_model.root_body)
        self.ids = {k: model.camera_name2id(v) for k, v in CAMERAS.items()}
        pads = self.robot.gripper.important_geoms
        self.pads = [[model.geom_name2id(n) for n in pads[k]]
                     for k in ("left_fingerpad", "right_fingerpad")]
        self.table = np.asarray(env.env.table_offset).copy()
        self.flips = {}

    def rgb(self, obs):
        return {key: np.ascontiguousarray(obs[name + "_image"][::-1, ::-1])
                for key, name in CAMERAS.items()}

    def state(self, obs, step, version_step, grip):
        data = self.sim.data
        pad = [data.geom_xpos[index].mean(axis=0).copy() for index in self.pads]
        cameras = {name: {"origin": data.cam_xpos[i].copy().tolist(),
                          "R": data.cam_xmat[i].reshape(3, 3).copy().tolist(),
                          "fov_deg": float(self.sim.model.cam_fovy[i])}
                   for name, i in self.ids.items()}
        return dict(step=step, version_step=version_step, tcp=np.mean(pad, axis=0).tolist(),
                    pads=[p.tolist() for p in pad], width=float(np.linalg.norm(pad[1] - pad[0])),
                    eef=obs["robot0_eef_pos"].tolist(), quat=obs["robot0_eef_quat"].tolist(),
                    joints=np.asarray(self.robot._joint_positions).copy().tolist(),
                    fingers=obs["robot0_gripper_qpos"].tolist(), grip=grip,
                    base=data.body_xpos[self.base].copy().tolist(),
                    base_R=data.body_xmat[self.base].reshape(3, 3).copy().tolist(),
                    table=self.table.tolist(), cameras=cameras)

    def query_pictures(self, obs, dest):
        low = self.rgb(obs)
        for name, camera in CAMERAS.items():
            raw = self.sim.render(camera_name=camera, width=768, height=768)
            # Match the public native RGB convention using the same RGB method as initial_views.py.
            variants = (raw, raw[::-1], raw[:, ::-1], raw[::-1, ::-1])
            if name not in self.flips:
                def image_error(i):
                    small = np.asarray(Image.fromarray(variants[i]).resize((256, 256)), dtype=np.int16)
                    return np.abs(small - low[name]).mean()
                self.flips[name] = min(range(4), key=image_error)
            Image.fromarray(variants[self.flips[name]]).save(dest / (name + ".png"))

    def action(self, request, state):
        position = np.array(state["tcp"])
        translation = np.zeros(3)
        if "target" in request or "delta" in request:
            goal = np.array(request["target"]) if "target" in request else position + request["delta"]
            goal = np.clip(goal, self.table + WORKSPACE_LOW, self.table + WORKSPACE_HIGH)
            translation = goal - position
        rotation = np.asarray(request.get("rot", [0., 0., 0.]), dtype=float)
        for vector, limit in ((translation, MAX_TRANSLATION), (rotation, MAX_ROTATION)):
            norm = np.linalg.norm(vector)
            if norm > limit:
                vector *= limit / norm
        ctrl = self.robot.controller
        if not ctrl.use_delta:
            raise RuntimeError("Native controller must use Cartesian delta commands")
        low, high = np.asarray(ctrl.output_min), np.asarray(ctrl.output_max)
        inp_low, inp_high = np.asarray(ctrl.input_min), np.asarray(ctrl.input_max)
        delta = np.clip(np.r_[translation, rotation], low, high)
        controls = inp_low + (delta - low) * (inp_high - inp_low) / (high - low)
        return np.r_[controls, request.get("grip", state["grip"])]
