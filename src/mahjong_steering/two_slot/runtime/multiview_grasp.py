"""Project RGB-selected grasp targets into fixed and moving robot cameras."""
import json
from pathlib import Path
import time
import uuid

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from shared_pick import PointUnavailable


CAMERAS=(('agentview','observation/image'),('robot0_eye_in_hand','observation/wrist_image'))


def parameters(env, name):
    sim=env.sim
    camera=sim.model.camera_name2id(name)
    return dict(origin=sim.data.cam_xpos[camera].copy().tolist(),
                rotation=sim.data.cam_xmat[camera].reshape(3,3).copy().tolist(),
                vfov=float(sim.model.cam_fovy[camera]))


def project(world, cam, size):
    """Image centers in the native dataset's display orientation (both-axis flip)."""
    local=(np.atleast_2d(world)-cam['origin'])@np.asarray(cam['rotation'])
    depth=-local[:,2]
    f=.5*size/np.tan(np.deg2rad(cam['vfov'])/2)
    uv=(size-1)/2 - f*local[:,:2]/np.maximum(depth[:,None],1e-12)
    return uv,(depth>1e-6)&(uv[:,0]>=0)&(uv[:,0]<size)&(uv[:,1]>=0)&(uv[:,1]<size)


def describe_camera_points(env, xyz, size=224):
    out={}
    for name,_ in CAMERAS:
        camera=parameters(env,name)
        uv,visible=project(xyz,camera,size)
        out[name]=dict(camera=camera,uv=uv.tolist(),in_frame=visible.tolist())
    return out


def render_policy_marks(obs, projections, contacts, prompt):
    modified=dict(obs)
    for name,key in CAMERAS:
        picture=Image.fromarray(obs[key].copy())
        d=ImageDraw.Draw(picture)
        for i,(xy,visible) in enumerate(zip(projections[name]['uv'],projections[name]['in_frame'])):
            if not visible: continue
            x,y=np.rint(xy).astype(int)
            if contacts:
                color=('#52ff85','#ff4faa')[i]
                d.ellipse((x-2,y-2,x+2,y+2),outline=color,width=2)
            else:
                radius=8 if name=='agentview' else 12
                d.ellipse((x-radius,y-radius,x+radius,y+radius),outline='#00ffff',width=2)
        modified[key]=np.asarray(picture).copy()
    modified['prompt']=prompt
    return modified


def match_top_edges(wrist_rgb,cam,top):
    """Fit the known tabletop rectangle to wrist RGB gradients, with no scene object state."""
    gray=np.asarray(Image.fromarray(wrist_rgb).convert('L'),float)
    gy,gx=np.gradient(gray); magnitude=np.hypot(gx,gy)
    p=np.linspace(-1.,1.,21)
    perimeter=np.concatenate([np.column_stack((.010*p,.015*np.ones_like(p))),
        np.column_stack((.010*p,-.015*np.ones_like(p))),
        np.column_stack((.010*np.ones_like(p),.015*p)),
        np.column_stack((-.010*np.ones_like(p),.015*p))])
    scores=[]
    for angle in np.arange(0.,180.,3.):
        ca,sa=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        rotation=np.array([[ca,-sa],[sa,ca]])
        offsets=perimeter@rotation.T
        for dx in (-.002,0.,.002):
            for dy in (-.002,0.,.002):
                center=np.asarray(top)+[dx,dy,0.]
                xyz=center+np.column_stack((offsets,np.zeros(len(offsets))))
                uv,visible=project(xyz,cam,256)
                if not visible.all(): continue
                gradients=map_coordinates(magnitude,[uv[:,1],uv[:,0]],order=1)
                scores.append((float(np.mean(gradients)),angle,dx,dy))
    if not scores: raise PointUnavailable('no_visible_affordance_candidates')
    quality,angle,dx,dy=max(scores)
    center=np.asarray(top)+[dx,dy,0.]
    theta=np.deg2rad(angle)
    short=np.array([np.cos(theta),np.sin(theta),0.])
    long=np.array([-np.sin(theta),np.cos(theta),0.])
    # One pair of contact points at half-height on each opposing pair of faces.
    mid=center-np.array([0.,0.,.020])
    return dict(center_top=center.tolist(),angle_deg=float(angle),mean_edge_score=quality,
                candidates=[(mid+np.outer([-1,1],axis*half)).tolist() for axis,half in ((short,.010),(long,.015))])


def select_contact_pair(env,raw_obs,target,inbox,evidence):
    raw=raw_obs['robot0_eye_in_hand_image'][::-1,::-1].copy()
    cam=parameters(env,'robot0_eye_in_hand')
    fit=match_top_edges(raw,cam,target)
    # Two identical crops; only the proposed pair changes. Show top projections to reveal opposing faces.
    xy,vis=project(target,cam,256)
    if not vis[0]: raise PointUnavailable('target_outside_wrist')
    cx,cy=np.rint(xy[0]).astype(int)
    base=Image.fromarray(raw)
    board=Image.new('RGB',(768,418),(28,33,38))
    drawer=ImageDraw.Draw(board)
    for i,pair in enumerate(fit['candidates']):
        rgb=base.copy();d=ImageDraw.Draw(rgb)
        uv,ok=project(np.asarray(pair)+[0,0,.020],cam,256)
        if not ok.all(): raise PointUnavailable('candidate_outside_wrist')
        for (x,y),color in zip(uv,('#52ff85','#ff4faa')):
            x,y=np.rint([x,y]).astype(int)
            d.ellipse((x-2,y-2,x+2,y+2),outline=color,width=1)
        crop=rgb.crop((cx-40,cy-40,cx+40,cy+40)).resize((384,384),Image.NEAREST)
        board.paste(crop,(i*384,28))
        drawer.text((i*384+12,8),'PAIR {}'.format(i+1),fill='white')
    prompt=('Two possible pairs of opposing grasp faces are shown on identical wrist-camera crops of the upright loose tile. '
        'The green and pink rings indicate the top edges of the candidate faces. The parallel fingers in this task close approximately '
        'left-to-right in the wrist view. Choose the pair that straddles the tile most centrally along that closing direction. '
        'If neither is reasonable, abstain. Reply only as {"choice":1}, {"choice":2} or {"choice":null}.')
    token=uuid.uuid4().hex
    dest=Path(inbox)/token;dest.mkdir(parents=True)
    board.save(evidence/'affordance_input.png');board.save(dest/'image.png')
    Image.fromarray(raw).save(evidence/'affordance_wrist_raw_display.png')
    (dest/'question.txt').write_text(prompt)
    (evidence/'affordance_candidates.json').write_text(json.dumps(dict(fit=fit,request_id=token,prompt=prompt,camera=cam),indent=2))
    until=time.monotonic()+1500;response=dest/'response.json'
    while not response.is_file() and time.monotonic()<until: time.sleep(.5)
    if not response.is_file(): raise PointUnavailable('affordance_observer_timeout')
    text=response.read_text()
    (evidence/'affordance_response_raw.json').write_text(text)
    try: choice=json.loads(text)['choice']
    except (ValueError,TypeError,KeyError): raise PointUnavailable('invalid_affordance_response')
    if choice is None: raise PointUnavailable('affordance_abstained')
    if type(choice) is not int or choice not in (1,2): raise PointUnavailable('invalid_affordance_choice')
    return np.asarray(fit['candidates'][choice-1])
