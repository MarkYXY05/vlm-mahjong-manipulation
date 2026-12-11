"""Stage geometry evaluated with native support, contact and latched-fall measurements."""
import numpy as np
def measure(row,e,reference,stage):
    theta=e["row_yaw_rad"]; axis=np.array([-np.sin(theta),np.cos(theta)]); normal=np.array([np.cos(theta),np.sin(theta)])
    p=row["positions"][:3,:2];center=np.array(e["target_xy"]);foot=row["footprint"][:3]@axis
    xy=(p-center)@axis
    left=float(foot[1].max());right=float(foot[2].min());origin=float(center@axis)
    adjacent=np.array([foot[0].min()-left,right-foot[0].max()])
    supported=row["base_on_table"][:3]&~row["side_support"][:3]
    out=(np.array([reference[1]-xy[1],xy[2]-reference[2]]) if stage=="open"
         else np.array([xy[1]-reference[1],reference[2]-xy[2]]))
    margin=np.array([origin-left,right-origin])
    depth=(p-center)@normal
    if stage=="open":
        error=max(0.,.032-(right-left))+np.maximum(.015-margin,0.).sum()+np.maximum(.002-out,0.).sum()
        ok=(error<=1e-7 and max(abs(depth[1:]))<=.020 and supported[1:].all()
            and not row["robot_contact"][1:3].any())
    else:
        error=np.maximum(adjacent-.009,0.).sum()+np.maximum(-.002-adjacent,0.).sum()+max(0.,np.ptp(depth)-.012)+np.maximum(.002-out,0.).sum()
        ok=(error<=1e-7 and xy[1]<xy[0]<xy[2] and supported.all() and not row["robot_contact"][:3].any()
            and np.linalg.norm(p[0]-center)<=.020)
    return dict(clear_m=float(right-left),margins_m=margin.tolist(),adjacent_m=adjacent.tolist(),
        signed_neighbor_motion_m=out.tolist(),center_row_m=xy.tolist(),depth_spread_m=float(np.ptp(depth)),
        error_m=float(error),instant=bool(ok),base=supported.tolist(),tilt_deg=row["tilt_deg"][:3].tolist(),
        robot_contact=row["robot_contact"][:3].tolist())
def axial(row,e):
    a=e["row_yaw_rad"];return (row["positions"][:3,:2]-e["target_xy"])@np.array([-np.sin(a),np.cos(a)])
def qualified(rows,e,ref,stage,fallen):
    # Control-frame dwell, following native side-support/fall supervision at every 500 Hz substep.
    n=5 if stage=="open" else 20
    return len(rows)>=n and not any(fallen) and all(measure(r,e,ref,stage)["instant"] for r in rows[-n:])
