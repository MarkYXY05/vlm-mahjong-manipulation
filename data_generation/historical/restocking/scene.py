"""Staggered three-rack restocking with a contact-driven Franka Panda."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from paths import ASSETS, OUTPUT

DT, SUBSTEPS = 0.002, 20
TABLE, WIDTH, DEPTH, HEIGHT = 0.075, 0.030, 0.020, 0.040
COLORS = {"red": ".79 .18 .14", "blue": ".11 .40 .85", "gold": ".83 .56 .09"}
GROUPS = tuple(COLORS)
HOME = np.array([0.0, -0.3, 0.0, -2.15, 0.0, 1.85, 0.7854])
TARGET_ROT = np.diag([1.0, -1.0, -1.0])
STATE = mj.mjtState.mjSTATE_INTEGRATION


def vec(a):
    return " ".join(f"{x:.10g}" for x in a)


def make_layout(seed):
    rng = np.random.default_rng(seed)
    # Counterbalanced by construction in each independent six-layout block.
    target = GROUPS[(seed // 2) % 3]
    blocked = bool(seed % 2)
    objects, marks = [], {}
    for i, group in enumerate(GROUPS):
        rx = float(rng.uniform(0.46, 0.51))
        ry = float((i - 1) * 0.115 + rng.uniform(-0.009, 0.009))
        gap = (
            rng.uniform(0.026, 0.029)
            if group == target and blocked
            else rng.uniform(0.044, 0.050)
        )
        left = rx - WIDTH - gap
        n = int(rng.integers(3 if group == target else 2, 5))
        marks[group] = [rx - 0.025, ry - 0.041]
        if group == target:
            # A staggered six can occupy the finger corridor without occupying the
            # final footprint of the four. Its original position remains restorable.
            six_x = (
                rx - 0.082 + rng.uniform(-0.003, 0.003)
                if blocked
                else left - rng.uniform(0.053, 0.063)
            )
            six_y = (
                ry + rng.uniform(0.023, 0.026)
                if blocked
                else ry + rng.uniform(-0.003, 0.003)
            )
            entries = [(3, left, ry), (5, rx, ry), (6, six_x, six_y)]
            if n == 4:
                entries.append((7, rx + 0.035, ry))
        else:
            entries = [(3, left, ry), (5, rx, ry)]
            for j in range(n - 2):
                entries.append((7 + j, rx + (j + 1) * 0.035, ry))
        for rank, x, y in entries:
            objects.append(
                dict(
                    id=f"{group}_{rank}",
                    group=group,
                    rank=rank,
                    xy=[float(x), float(y + rng.uniform(-0.002, 0.002))],
                    yaw=float(rng.uniform(-0.038, 0.038)),
                )
            )
    objects.append(
        dict(
            id="incoming_4",
            group="incoming",
            rank=4,
            xy=[float(rng.uniform(0.36, 0.385)), float(rng.uniform(-0.203, -0.185))],
            yaw=float(rng.uniform(-0.05, 0.05)),
        )
    )
    names = [a["id"] for a in objects]
    return dict(
        seed=seed,
        target=target,
        objects=objects,
        markers=marks,
        parking=[0.355, 0.188],
        requested_slot=[target + "_3", target + "_5"],
        blocker=target + "_6",
        incoming="incoming_4",
        width=WIDTH,
        depth=DEPTH,
        height=HEIGHT,
        table_z=TABLE,
        protected=[
            k for k in names if k not in {target + "_3", target + "_6", "incoming_4"}
        ],
        instruction=(
            f"Restock the {target}-marked row with the incoming four between "
            "its three and five. Make space if needed; temporarily park its six on "
            "the white square if it blocks opening. Close the row, return the six "
            "to its original footprint, and keep every standing tile upright."
        ),
    )


def xml_for(layout, visual=False):
    root = ET.parse(ASSETS / "panda.xml").getroot()
    root.find("compiler").set("meshdir", str((ASSETS / "assets").resolve()))
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    if not visual:
        # Visual-only triangles are excluded in collection, physical colliders are identical.
        for body in world.iter("body"):
            for geom in list(body.findall("geom")):
                if geom.get("class") == "visual":
                    body.remove(geom)
        meshes = {g.get("mesh") for g in world.iter("geom")}
        asset = root.find("asset")
        for mesh in list(asset.findall("mesh")):
            if mesh.get("name", Path(mesh.get("file")).stem) not in meshes:
                asset.remove(mesh)
    root.find("option").attrib.update(timestep=str(DT), gravity="0 0 -9.81")
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    ET.SubElement(
        world.find(".//body[@name='hand']"),
        "site",
        name="grasp",
        pos="0 0 .103",
        size=".001",
        rgba="0 0 0 0",
    )
    ET.SubElement(root, "visual").append(
        ET.Element("global", offwidth="840", offheight="640")
    )
    ET.SubElement(world, "light", pos=".3 -.4 1.4", dir="0 .25 -1", diffuse=".9 .9 .9")
    ET.SubElement(world, "light", pos="1 .6 1.0", dir="-.3 -.4 -1", diffuse=".6 .6 .6")
    camera = np.array([0.57, -0.74, 0.85])
    z = camera - np.array([0.455, 0.0, TABLE + 0.035])
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos=vec(camera),
        xyaxes=vec([*x, *np.cross(z, x)]),
        fovy="33",
    )
    ET.SubElement(
        world,
        "geom",
        name="surface",
        type="box",
        pos=vec([0.51, 0, TABLE - 0.025]),
        size=".25 .285 .025",
        rgba=".18 .33 .29 1",
        friction=".7 .006 .0002",
    )
    for group, xy in layout["markers"].items():
        ET.SubElement(
            world,
            "site",
            name="mark_" + group,
            type="cylinder",
            pos=vec([*xy, TABLE + 0.00025]),
            size=".012 .0003",
            rgba=COLORS[group] + " 1",
        )
    ET.SubElement(
        world,
        "site",
        name="parking",
        type="box",
        pos=vec([*layout["parking"], TABLE + 0.0002]),
        size=".028 .024 .0003",
        rgba=".97 .96 .91 1",
    )
    for o in layout["objects"]:
        b = ET.SubElement(
            world,
            "body",
            name=o["id"],
            pos=vec([*o["xy"], TABLE + HEIGHT / 2]),
            euler=vec([0, 0, o["yaw"]]),
        )
        ET.SubElement(b, "freejoint", name="joint_" + o["id"])
        ET.SubElement(
            b,
            "geom",
            name="tile_" + o["id"],
            type="box",
            size=vec([WIDTH / 2, DEPTH / 2, HEIGHT / 2]),
            mass=".029",
            friction=".8 .006 .0002",
            rgba=".95 .92 .79 1",
            solref=".008 1",
        )
        color = COLORS.get(o["group"], ".22 .49 .25") + " 1"
        for p in range(o["rank"]):
            px = (p % 3 - 1) * 0.005
            pz = (1 - p // 3) * 0.005
            ET.SubElement(
                b,
                "site",
                type="sphere",
                pos=vec([px, -DEPTH / 2, pz]),
                size=".0018",
                rgba=color,
            )
        ET.SubElement(
            b,
            "site",
            type="box",
            pos=vec([0, 0, HEIGHT / 2]),
            size=".01 .003 .00025",
            rgba=color,
        )
    return ET.tostring(root, encoding="unicode")


class Scene:
    def __init__(self, layout, visual=False):
        self.layout = layout
        self.model = mj.MjModel.from_xml_string(xml_for(layout, visual))
        self.d = mj.MjData(self.model)
        self.ik = mj.MjData(self.model)
        self.d.qpos[:7] = HOME
        self.d.qpos[7:9] = 0.027
        self.d.ctrl[:7] = HOME
        self.d.ctrl[7] = 172
        self.site = self.model.site("grasp").id
        self.names = [o["id"] for o in layout["objects"]]
        self.bodies = np.array([self.model.body(k).id for k in self.names])
        self.geoms = np.array([self.model.geom("tile_" + k).id for k in self.names])
        self.table = self.model.geom("surface").id
        self.geom_lookup = {int(g): i for i, g in enumerate(self.geoms)}
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self.nstate = mj.mj_stateSize(self.model, STATE)
        mj.mj_forward(self.model, self.d)
        self.qtarget = HOME.copy()
        self.rot = TARGET_ROT

    def index(self, name):
        return self.names.index(name)

    def pos(self, name):
        return self.d.xpos[self.bodies[self.index(name)]].copy()

    def state(self):
        s = np.empty(self.nstate)
        mj.mj_getState(self.model, self.d, s, STATE)
        return s

    def restore(self, s):
        mj.mj_setState(self.model, self.d, s, STATE)
        mj.mj_forward(self.model, self.d)
        self.qtarget = self.d.ctrl[:7].copy()

    def inverse(self, xyz):
        k, m = self.ik, self.model
        q = self.qtarget.copy()
        for _ in range(9):
            k.qpos[:7] = q
            mj.mj_kinematics(m, k)
            mj.mj_comPos(m, k)
            p_err = xyz - k.site_xpos[self.site]
            r_err = Rotation.from_matrix(
                self.rot @ k.site_xmat[self.site].reshape(3, 3).T
            ).as_rotvec()
            if max(np.linalg.norm(p_err), np.linalg.norm(r_err) * 0.2) < 0.00008:
                break
            mj.mj_jacSite(m, k, self.jacp, self.jacr, self.site)
            jac = np.vstack((self.jacp[:, :7], 0.38 * self.jacr[:, :7]))
            change = jac.T @ np.linalg.solve(
                jac @ jac.T + 0.0015**2 * np.eye(6), np.r_[p_err, 0.38 * r_err]
            )
            q = np.clip(
                q + np.clip(change, -0.12, 0.12),
                m.jnt_range[:7, 0] + 0.001,
                m.jnt_range[:7, 1] - 0.001,
            )
        self.qtarget = q
        return q

    def step(self, xyz, grip, yaw=0.0):
        self.rot = (
            Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix() @ TARGET_ROT
            if yaw
            else TARGET_ROT
        )
        self.d.ctrl[:7] = self.inverse(np.asarray(xyz))
        self.d.ctrl[7] = grip
        mj.mj_step(self.model, self.d, nstep=SUBSTEPS)
        mj.mj_forward(self.model, self.d)

    def support(self):
        # Distal-side contact with the table or a supporting tile. A standing tile
        # contacts the table solely at its base and cannot satisfy this condition.
        r = self.d.xmat[self.bodies].reshape(-1, 3, 3)
        tilt = np.rad2deg(np.arccos(np.clip(r[:, 2, 2], -1, 1)))
        supported = np.zeros(len(self.names), dtype=bool)
        base = np.zeros(len(self.names), dtype=bool)
        for c in self.d.contact:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a not in self.geom_lookup or (
                    b != self.table and b not in self.geom_lookup
                ):
                    continue
                i = self.geom_lookup[a]
                if r[i, 2, 2] > 0.985:
                    if b == self.table:
                        base[i] = True
                    continue
                p = c.pos - self.d.xpos[self.bodies[i]]
                local = r[i].T @ p
                if (
                    b == self.table
                    and local[2] < -0.40 * HEIGHT
                    and abs(c.frame[2]) > 0.7
                ):
                    base[i] = True
                if (
                    local[2] > 0.22 * HEIGHT
                    and p[2] < 0.001
                    and abs(c.frame[0:3][2]) > 0.22
                ):
                    supported[i] = True
        return tilt, supported, base
