"""Post-run measurements on logged control states; no ground truth is delivered to an actor."""
import csv,json,sys
from pathlib import Path
import numpy as np
from scene import make

def longest(mask,t):
    starts=np.flatnonzero(mask & ~np.r_[False,mask[:-1]])
    ends=np.flatnonzero(mask & ~np.r_[mask[1:],False])
    return max((t[j]-t[i] for i,j in zip(starts,ends)),default=0.)
def run(p):
    groups=[];es=json.loads((p/"protocol.json").read_text())["families"]
    for e in es:
        if e["cue"]!="fixed":continue
        f=p/"families"/e["family"];source=json.loads((f/"source.json").read_text())
        env,_=make(e,p)
        try:
            env.reset();monitor=env.physical_monitor
            with np.load(f/"source_controls.npz") as z,np.load(f/"source_physics.npz") as phys:
                states=z["states"];phases=z["phase"];actions=z["actions"];t=phys["t"]-phys["t"][0]
                pickup=np.flatnonzero(phases=="grasp_corridor")
                close=next((int(i) for i in pickup if actions[i,6]>.5),None)
                limit=(pickup[-1]+1)/20+1e-8 if len(pickup) else 0
                during=t<=limit
                wrong=[name for obj,name in enumerate(env.physical_monitor.spec.object_names) if obj!=0 and longest(phys["pad_contacts"][during,obj].all(-1),t[during])>=.1-1e-8]
                def sample(frame):
                    env.sim.set_state_from_flattened(states[frame]);env.sim.forward();row=monitor.sample()
                    idx=int(np.argmin(abs(t-frame/20)))
                    np.testing.assert_allclose(row["positions"],phys["positions"][idx],atol=1e-7,rtol=0)
                    return row
                err=None
                if close is not None:
                    row=sample(close);pads=np.stack([monitor.audit_data.geom_xpos[sorted(ids)].mean(axis=0) for ids in monitor.pad_ids])
                    err=float(1000*np.linalg.norm(pads.mean(0)[:2]-row["positions"][0,:2]))
                sw=source["events"].get("switch_frame");status="unreached"
                if sw is not None:
                    row=sample(sw);on_table=bool(row["base_on_table"][0] and not row["side_support"][0] and not row["robot_contact"][0])
                    status=("seated" if monitor.accumulator._selected(row) else "misplaced") if on_table else "unresolved_or_in_contact"
                groups.append(dict(family=e["family_id"],loc=e["loc"],close_frame=close,pad_tile_xy_error_mm=err,wrong_tile_grasp=bool(wrong),
                                   wrong_tile_names=" ".join(wrong),gate_physical_state=status))
        finally:env.close()
    with (p/"physical_review.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]),lineterminator="\n");w.writeheader();w.writerows(groups)
if __name__=="__main__":run(Path(sys.argv[1]))
