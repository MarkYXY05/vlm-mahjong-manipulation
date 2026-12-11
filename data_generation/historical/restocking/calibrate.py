"""Gravity-only controls for a released tile, including a supported lean."""

from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scene import Scene, make_layout, TABLE, WIDTH, DEPTH, HEIGHT, OUTPUT, SUBSTEPS
from episodes import dump


def main():
    out = OUTPUT / "physics_controls"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    traces = {}
    for axis, angles in [
        ("x", [0, 15, 24, 30, 45, 75]),
        ("y", [25, 33, 40, 55]),
        ("lean", [32]),
    ]:
        for deg in angles:
            layout = make_layout(600)
            s = Scene(layout)
            tile = s.index("incoming_4")
            adr = s.model.joint("joint_incoming_4").qposadr[0]
            w = DEPTH if axis in ("x", "lean") else WIDTH
            angle = np.deg2rad(deg)
            s.d.qpos[adr + 2] = (
                TABLE + (HEIGHT * np.cos(angle) + w * np.sin(angle)) / 2 + 0.00005
            )
            quat = Rotation.from_euler("x" if axis == "lean" else axis, angle).as_quat()
            s.d.qpos[adr + 3 : adr + 7] = quat[[3, 0, 1, 2]]
            if axis == "lean":
                # A heavy free-standing neighbour, used only in this calibration.
                support = s.model.joint("joint_red_3").qposadr[0]
                s.d.qpos[support : support + 3] = [
                    s.d.qpos[adr],
                    s.d.qpos[adr + 1] - 0.030,
                    TABLE + HEIGHT / 2,
                ]
                s.d.qpos[support + 3 : support + 7] = [1, 0, 0, 0]
                body = s.model.body("red_3").id
                s.model.body_mass[body] *= 100
                s.model.body_inertia[body] *= 100
            mj.mj_forward(s.model, s.d)
            values = []
            for _ in range(50):
                mj.mj_step(s.model, s.d, nstep=SUBSTEPS)
                mj.mj_forward(s.model, s.d)
                tilt, side, base = s.support()
                values.append([s.d.time, tilt[tile], side[tile], base[tile]])
            v = np.asarray(values)
            traces[f"{axis}_{deg}"] = v
            detected = bool(np.any(v[2:, 2] * v[1:-1, 2] * v[:-2, 2]))
            expected = (
                False if axis == "lean" else deg > np.rad2deg(np.arctan(w / HEIGHT))
            )
            rows.append(
                dict(
                    axis=axis,
                    initial_deg=deg,
                    final_deg=round(v[-1, 1], 2),
                    expected_fall=bool(expected),
                    detected_fall=detected,
                    base_contact_at_end=bool(v[-1, 3]),
                )
            )
    dump(out / "gravity_controls.json", rows)
    np.savez(out / "control_trajectories.npz", **traces)
    print(rows)


if __name__ == "__main__":
    main()
