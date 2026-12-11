import sys,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects
from scene import make
from shared_pick import camera_calibration,ApproachConfig,pixel_at_top
from policy_io import SETTLE_ACTION
p=Path(sys.argv[1]);es=json.load(open(p/'protocol.json'))['families']
for e in es[:3]:
 env,s=make(e,p)
 try:
  obs=env.reset()
  for _ in range(10):obs,*_=env.step(SETTLE_ACTION)
  rgb=obs['agentview_image'][::-1,::-1];im=Image.fromarray(rgb);im.resize((512,512)).save(p/(e['family']+'.png'))
  f=rgb.astype(float);r,g,b=f.transpose(2,0,1);cal=camera_calibration(env)
  for key,mask,ht in [('ink',(r>1.5*g+10)&(b>1.5*g+10)&(r>55)&(b>50),.04),('blue',(b>r*1.23)&(g>r*1.17)&(g>60),0)]:
   labs,n=label(mask)
   for i,sl in enumerate(find_objects(labs)):
    if sl is None:continue
    ys,xs=np.where(labs[sl]==i+1)
    if len(xs)<2:continue
    u=float(xs.mean()+sl[1].start);v=float(ys.mean()+sl[0].start)
    try:w=pixel_at_top(dict(visible=True,u=(u+.5)*3-.5,v=(v+.5)*3-.5),cal,ht,ApproachConfig())
    except Exception:continue
    print(e['family'],key,len(xs),np.round(w[:2],3))
  print('actual',e['incoming_xy'],e['target_xy'],env.physical_monitor.spec.object_names)
 finally:env.close()
