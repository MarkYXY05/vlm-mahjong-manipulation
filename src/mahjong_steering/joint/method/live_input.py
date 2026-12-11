"""Construct deployable markerless features from a real observer's answer, RGB and robot state."""
import numpy as np
from scipy.ndimage import label,find_objects
from PIL import Image
from markerless_crops import track_history,crop
from pack_v2 import conditioning
from slot_vision import localize_layout
from policy_io import prepare_observation
from shared_pick import ApproachConfig,pixel_at_top,PointUnavailable
from scenes_f import IDS

def point(p):return dict(visible=False) if p is None else dict(visible=True,u=float(p[0]),v=float(p[1]))
def estimated(raw,choice,cal,prior=None):
    current=dict(raw.get('anchors',{}));incoming=raw.get('incoming'); old=prior or {}
    # A hidden stationary anchor can use its last actual visual observation; never invent a contact point.
    anchors={k:current.get(k) if current.get(k) is not None else old.get('anchors',{}).get(k) for k in IDS[1:]}
    inc=incoming if incoming is not None else old.get('incoming')
    try:
        loc=localize_layout(dict(incoming=point(inc),anchors={k:point(v) for k,v in anchors.items()},selected_pair=choice['pair'],
            selection_reason=choice.get('reason','')),cal,ApproachConfig())
    except ValueError as ex:
        raise PointUnavailable('inconsistent_visual_geometry: '+str(ex)) from ex
    return loc,dict(anchors=anchors,incoming=inc,box_top=raw.get('box_top') if raw.get('box_top') is not None else old.get('box_top'))
def world(p,cal,h):return None if p is None else pixel_at_top(point(p),cal,h,ApproachConfig())
def box_crop(im):
    a=im.astype(int);r,g,b=np.moveaxis(a,2,0);mask=(r>65)&(r>1.65*g)&(g>1.5*b)&(g>15)&(b<90)
    groups,n=label(mask);items=find_objects(groups)
    hits=[(int((groups[sl]==i+1).sum()),sl) for i,sl in enumerate(items) if sl is not None]
    if not hits or max(h[0] for h in hits)<6:return np.zeros((3,64,64),np.uint8),False
    _,sl=max(hits,key=lambda z:z[0]);return crop(im,[sl[1].start,sl[0].start,sl[1].stop,sl[0].stop]),True
def build(hist,loc,cal,rig,choice,seen_box,box_mode,seated,actions):
    tracking=track_history(hist,loc,cal,rig);a=conditioning(loc,hist[-1]);rgb=[];prop=[]
    objects=tracking['object_rgb'];vis=tracking['object_visible']
    if seen_box:
        box=[];v=[]
        for frame in hist:
            crops=[];valid=[]
            for n in ('agentview_image','robot0_eye_in_hand_image'):
                c,b=box_crop(frame[n][::-1,::-1]);crops.append(c);valid.append(b)
            box.append(crops);v.append(valid)
        objects=np.concatenate([objects,np.asarray(box)[:,None]],1);vis=np.concatenate([vis,np.asarray(v)[:,None]],1)
        a.update(roles=np.vstack([a['roles'],[0,0,0]]),slot_anchor_mask=np.vstack([a['slot_anchor_mask'],[False,False]]),object_valid=np.ones(6,bool))
    for frame in hist:
        inp=prepare_observation(frame,choice['prompt']);rgb.append(np.stack([inp[k].transpose(2,0,1) for k in ('observation/image','observation/wrist_image')]))
        prop.append(inp['observation/state'])
    n=len(a['roles']);names=IDS+(['box'] if seen_box else []);pa=np.zeros((n,5),bool);pa[1:5,0]=True;pa[0,0]=seated
    selected=a['slot_anchor_mask'].any(-1);pa[1:5,1]=~selected[1:5];pa[1:5,2]=True;pa[0,3]=seated
    if seen_box:pa[-1,1]=box_mode=='fixed';pa[-1,4]=choice['stage']=='return'
    moving=np.array([k in choice.get('permitted',[]) for k in names])
    cue=np.zeros(8,np.float32)
    for key,sl in [('contact',slice(0,2)),('stop',slice(4,6))]:
        if choice.get(key) is not None:cue[sl]=2*(np.array(choice[key])+.5)/768-1;cue[6 if key=='contact' else 7]=1
    arr=np.array(choice.get('arrow') or [0,0],float);cue[2:4]=arr/max(np.linalg.norm(arr),1.)
    a.update(scene_rgb=np.stack(rgb),object_rgb=objects,object_visible=vis,proprio=np.asarray(prop),goal=np.array([1.,0,1,0],np.float32),
        object_features=vis.astype(np.float32),active_mask=pa[:,0],predicate_active=pa,move_permitted=moving,f_goal_cue=cue,f_held=np.array([bool(choice.get('held')),choice.get('held') is not None],np.float32),actions=actions)
    return a
