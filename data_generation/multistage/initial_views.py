"""Collect fixed and wrist reset images for the paired instruction annotation set."""
import argparse
import json
from pathlib import Path

from PIL import Image
import numpy as np
from multi_scene import make_case,prepare
from policy_io import SETTLE_ACTION
from shared_pick import camera_calibration


def collect(out):
    cases=[]
    for i in range(1,13):
        pair=[make_case(i,side) for side in ('a','b')]
        cases.extend(pair)
        folder=out/'initial_views_numbered_v2'/pair[0]['family_id']
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'views.json').exists():continue
        env,obs,_,_=prepare(pair[0])
        try:
            for _ in range(10): obs,_,_,_=env.step(SETTLE_ACTION.tolist())
            for camera,key,view in [('agentview','agentview_image','fixed'),('robot0_eye_in_hand','robot0_eye_in_hand_image','wrist')]:
                native=obs[key][::-1,::-1].copy()
                Image.fromarray(native).save(folder/(view+'_256.png'))
                raw=env.sim.render(camera_name=camera,width=768,height=768)
                # Render wrappers may flip vertically; align auxiliary high-resolution RGB
                # to the actual policy display frame without consulting object state.
                variants=[raw,raw[::-1],raw[:,::-1],raw[::-1,::-1]]
                def err(array):
                    small=np.asarray(Image.fromarray(array).resize((256,256)),dtype=float)
                    return np.abs(native.astype(float)-small).mean()
                high=min(variants,key=err)
                Image.fromarray(high).save(folder/(view+'_768.png'))
            (folder/'views.json').write_text(json.dumps(dict(family=pair[0]['family_id'],split='development',
                language=[e['language'] for e in pair],native_hw=256,aux_hw=768,settle_steps=10,
                fixed_calibration=camera_calibration(env)),indent=2,default=lambda x:x.tolist()))
        finally:env.close()
    (out/'development_registry.json').write_text(json.dumps(cases,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);collect(p.parse_args().output)
