"""Stage-boundary requests to a real visual observer. Publish only causal RGB, language and prior guidance."""
from pathlib import Path
import hashlib,json,os,shutil,time
import numpy as np
from PIL import Image
from scenes_f import DATA,read,write,setup
from policy_io import SETTLE_ACTION
from shared_pick import camera_calibration

PUBLIC=Path(os.environ["ASTRA_PUBLIC"])
def packet_id(*parts):
    import uuid
    return uuid.uuid5(uuid.NAMESPACE_DNS,"mahjong-f/"+"/".join(map(str,parts))).hex[:16]
def image_at(env, name):
    return np.ascontiguousarray(env.sim.render(camera_name=name,width=768,height=768)[::-1,::-1])
def packet(key,env,obs,orders,history,kind="reset",previous=None):
    p=PUBLIC/kind/key;p.mkdir(exist_ok=True,parents=True)
    if (p/"request.json").exists():return p
    fixed=image_at(env,"agentview");wrist=image_at(env,"robot0_eye_in_hand")
    Image.fromarray(fixed).save(p/"fixed.png");Image.fromarray(wrist).save(p/"wrist.png")
    if previous is not None:Image.fromarray(previous).save(p/"previous.png")
    write(p/"request.json",dict(kind=kind,orders=orders,history=history,coordinates="fixed.png in 768x768, origin top left; VLM sees both current views",
        semantics="a = pair on fixed image left, b = pair on right. Within a pair left and right mean displayed pixel x. Report genuinely visible cues, or abstain.",
        hand=dict(measured_gripper_qpos=obs['robot0_gripper_qpos'].tolist())))
    return p
def archive(p,out):
    response=p/"response.json"
    if not response.exists():raise FileNotFoundError(response)
    if (out/'response.json').is_file():
        for name in ('request.json','fixed.png','wrist.png','previous.png'):
            archived=out/name;current=p/name
            if archived.is_file()!=current.is_file() or archived.is_file() and archived.read_bytes()!=current.read_bytes():
                raise ValueError('Changed observation at same decision: '+str(out))
        return read(out/'response.json')
    original=response.read_bytes()
    data=json.loads(original)
    out.mkdir(exist_ok=True,parents=True)
    for name in ('fixed.png','wrist.png','previous.png','request.json'):
        if (p/name).is_file():shutil.copyfile(p/name,out/name)
    # Commit the identical bytes used for this action after all its input views are in place.
    temporary=out/'response.part'
    temporary.write_bytes(original);temporary.replace(out/'response.json')
    return data

def resets(i):
    cases=read(DATA/"registry.json")['cases'][2*i:2*i+2];e=cases[0];env,obs,mon,s=setup(e)
    try:
        t=0
        for _ in range(10):obs,*_=env.step(SETTLE_ACTION.tolist());t+=1
        # Vary the presentation order independently of which fixed side an instruction designates.
        if e["seed"]%3:cases=cases[::-1]
        p=packet(packet_id(e.get('view_id',e['family_id'])),env,obs,[c['language'] for c in cases],[],kind="reset")
        write(DATA/'families'/e.get('view_id',e['family_id'])/'reset.json',dict(packet=p.name,cases=[c['case_id'] for c in cases],calibration=camera_calibration(env),frame=t))
    finally:env.close()
if __name__=='__main__':
    import sys
    resets(int(sys.argv[1]))
