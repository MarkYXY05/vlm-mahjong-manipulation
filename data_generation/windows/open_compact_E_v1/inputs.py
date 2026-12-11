"""Build causal critic tensors from an RGB pickup click, visual row localization and registered task language."""
import itertools
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects
from scipy.optimize import linear_sum_assignment
from tile_vision import components,project
from interfaces import uv,crop
from shared_pick import PointUnavailable
from branches import read

def tops(img,ink,cal):
    points=[]
    for hit in components(img,ink):
        try:world=project(hit,cal,.040)
        except PointUnavailable:continue
        if np.max(np.abs(world[:2]))<.3:points.append(world)
    return np.asarray(points).reshape(-1,3)

def marker(rgb,cal):
    r,g,b=rgb.astype(int).transpose(2,0,1)
    mask=(b>g+8)&(g>r+8)&(r>35)&(r<155)&(g>85)&(g<190)&(b<205)
    groups,n=label(mask)
    boxes=[]
    for k,sl in enumerate(find_objects(groups),1):
        yy,xx=np.where(groups[sl]==k)
        boxes.append((len(xx),float(xx.mean()+sl[1].start),float(yy.mean()+sl[0].start)))
    for count,u,v in sorted(boxes,reverse=True):
        if count<6:break
        try:pt=project([u,v],cal,0.)
        except PointUnavailable:continue
        if -.15<pt[0]<.16 and 0<pt[1]<.21:return pt
    raise ValueError("blue tabletop region unresolved")

def scene_priors(f,source,key):
    stage=key.split("_")[0];first=key.endswith("_left")
    rgb=np.array(Image.open(f/"point_incoming/point_native_display.png"))
    cal=read(f/"calibration.json")
    ans=source["points"]["incoming"]["pixel"]
    u,v=[int(round((ans[k]+.5)/3-.5)) for k in ("u","v")]
    ink=rgb[v,u];incoming=np.asarray(source["points"]["incoming"]["world"])
    center0=marker(rgb,cal);pts=tops(rgb,ink,cal);pairs=[]
    for a,b in itertools.combinations(pts,2):
        if a[1]>b[1]:a,b=b,a
        length=np.linalg.norm(a[:2]-b[:2]);mid=(a+b)/2
        if .039<length<.072 and b[1]-a[1]>.035 and abs(b[0]-a[0])<.026:
            pairs.append((np.linalg.norm(mid[:2]-center0[:2]),a,b))
    if not pairs:raise ValueError("standing neighbor pair unresolved in reset image")
    dist,left,right=min(pairs,key=lambda z:z[0])
    if dist>.034:raise ValueError("standing neighbor pair ambiguous at blue marker")
    center=(left+right)/2;axis=(right-left)/np.linalg.norm(right-left)
    if stage=="open":prior=np.stack([incoming,left if first else center-axis*.053,right])
    else:prior=np.stack([center,center-axis*(.054 if first else .035),center+axis*.054])
    with np.load(f/key/"overview.npz") as z:available=tops(z["rgb"][0],ink,cal);frame=int(z["frame"])
    used=np.zeros(3,bool)
    if len(available):
        cost=np.linalg.norm(prior[:,None,:2]-available[None,:,:2],axis=2);i,j=linear_sum_assignment(cost)
        for a,b in zip(i,j):
            if cost[a,b]<.019 and not (first and stage=="close" and a==0):
                prior[a]=available[b];used[a]=True
    return prior,center,cal,ink,dict(overview_frame=frame,overview_observed=used.tolist(),visual_top_world=prior.tolist(),visual_target_xy=center[:2].tolist())

def features(f,source,key):
    stage=key.split("_")[0]
    prior,center,cal,ink,detail=scene_priors(f,source,key)
    with np.load(f/key/"observation.npz") as z:
        rgb=z["rgb"];proprio=z["proprio"].astype("float32")
        objects=np.zeros((2,3,2,3,64,64),np.uint8);visible=np.zeros((2,3,2),bool)
        for h,w in itertools.product(range(2),range(2)):
            img=rgb[h,w];xyz=z["camera_xyz"][h,w];rot=z["camera_rot"][h,w];angle=z["fov"][h,w]
            pix=np.asarray([hit[:2] for hit in components(img,ink)]).reshape(-1,2)
            center_px=[];top_px=[];scales=[]
            for point in prior:
                c,scale=uv(point-[0,0,.020],xyz,rot,angle);t,_=uv(point,xyz,rot,angle)
                center_px.append(c);top_px.append(t);scales.append(scale)
            xy=np.array(center_px)
            if len(pix):
                diff=pix[None]-np.array(top_px)[:,None];cost=np.linalg.norm(diff,axis=2)
                gates=np.clip(np.asarray(scales)*.017,5.,48.)
                ii,jj=linear_sum_assignment(np.column_stack((np.where(cost<=gates[:,None],cost,1e6),np.full((3,3),1000.))))
                for i,j in zip(ii,jj):
                    if j<len(pix) and cost[i,j]<=gates[i]:xy[i]+=diff[i,j];visible[h,i,w]=True
            for i in range(3):
                if np.isfinite(scales[i]):objects[h,i,w]=crop(img,xy[i],int(np.clip(scales[i]*.080,24,208)))
        scene=np.stack([[np.asarray(Image.fromarray(v).resize((224,224),Image.BILINEAR)).transpose(2,0,1) for v in frame] for frame in rgb])
    detail["root_frame"]=int(source["roots"][key]["frame"])
    assert detail["overview_frame"]<=detail["root_frame"]-5
    detail["root_visible"]=visible.tolist()
    return dict(scene_rgb=scene,object_rgb=objects,proprio=proprio,goal=np.array([1,0,*center[:2],0,0,0,0,stage=="open",stage=="close"],np.float32),
           roles=np.array([[1,0,0],[0,1,0],[0,1,0]],np.float32),object_valid=np.ones(3,bool),active_mask=np.array([stage=="close",True,True]),
           object_features=visible.astype(np.float32)),detail
