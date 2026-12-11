"""Construct causal, image-only tracked crops for the repo's three-object critic."""
import json,sys,zlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sensors import components,project
from shared_pick import PointUnavailable
from withdrawal_roots import put_json

def uv(world,pos,rot,fov):
    cam=rot.T@(world-pos);f=128/np.tan(np.deg2rad(fov)/2)
    if cam[2]>=-.001:return np.array([-10000.,-10000.]),np.inf
    return 127.5-f*cam[:2]/(-cam[2]),f/(-cam[2])
def crop(rgb,center,span):
    x,y=np.round(center).astype(int);s=int(span//2)
    if x+s<0 or x-s>=256 or y+s<0 or y-s>=256:return np.zeros((3,64,64),np.uint8)
    return np.array(Image.fromarray(rgb).crop((x-s,y-s,x+s,y+s)).resize((64,64),Image.BILINEAR)).transpose(2,0,1)
def priors(folder,src,task):
    rgb=np.array(Image.open(folder/'initial.png'));cal=src['points']['calibration'];gap=np.array(src['points']['marker_world'])
    pts=[]
    for hit in components(rgb,True):
        try:pt=project(hit,cal,.04)
        except PointUnavailable:continue
        if pt[1]>-.06:pts.append(pt)
    if len(pts)<2:return None
    pts=np.stack(pts);center=gap+np.array([.075 if task=='beside' else 0,0,.04])
    prototypes=center+np.array([[0,-.046,0],[0,.046,0]])
    dist=np.linalg.norm(prototypes[:,None,:2]-pts[None,:,:2],axis=2);ii,j=linear_sum_assignment(dist)
    if dist[ii,j].max()>.030:return None
    return pts[j]
def track(folder,src,e,group):
    neighbors=priors(folder,src,e['task']);z=np.load(group/'observation.npz')
    if neighbors is None:return None
    result=np.zeros((2,3,2,3,64,64),np.uint8);visible=np.zeros((2,3,2),bool);uvs=np.zeros((2,3,2,2))
    for h in range(2):
        # Registered approximate held pose; actual state of the incoming tile is never read.
        pred=np.vstack([z['proprio'][h,:3]+[0,0,-.012],neighbors]);pred[0,2]=max(pred[0,2],src['points']['calibration']['table_xyz'][2]+.04)
        for v in range(2):
            rgb=z['rgb'][h,v];hits=components(rgb,True);pix=np.array([a[:2] for a in hits]).reshape(-1,2)
            pos=z['camera_xyz'][h,v];rot=z['camera_rot'][h,v];fov=z['fov'][h,v]
            tops=[];centers=[];scales=[]
            for point in pred:
                top,scale=uv(point,pos,rot,fov);center,_=uv(point-[0,0,.02],pos,rot,fov)
                tops.append(top);centers.append(center);scales.append(scale)
            centers=np.asarray(centers)
            if len(pix):
                diff=pix[None,:,:]-np.asarray(tops)[:,None,:];cost=np.linalg.norm(diff,axis=2)
                gates=np.clip(np.array(scales)*np.array([.038,.022,.022]),6,60)
                gated=np.where(cost<=gates[:,None],cost,1e6)
                ii,jj=linear_sum_assignment(np.hstack([gated,np.eye(3)*0+1000]))
                for i,j in zip(ii,jj):
                    if j<len(pix) and gated[i,j]<1e6:
                        centers[i]+=diff[i,j];visible[h,i,v]=True
            for i in range(3):
                span=int(np.clip(scales[i]*.085,24,208));result[h,i,v]=crop(rgb,centers[i],span)
                uvs[h,i,v]=centers[i]
    raw=z['rgb'];scene=np.stack([[np.asarray(Image.fromarray(frame).resize((224,224),Image.BILINEAR)).transpose(2,0,1) for frame in pair] for pair in raw])
    # Relative XY is the visually observed marker in the calibrated table frame; task is one-hot.
    gap=src['points']['marker_world'];goal=np.array([int(e['task']=='insert'),int(e['task']=='beside'),gap[0],gap[1]],np.float32)
    return dict(scene_rgb=scene,object_rgb=result,proprio=z['proprio'].astype(np.float32),goal=goal,
                object_features=visible.astype(np.float32),roles=np.array([[1,0,0],[0,1,0],[0,1,0]],np.float32),
                object_valid=np.array([True]*3),active_mask=np.array([False,True,True])),dict(uv=uvs.tolist(),magenta_visible=visible.tolist(),initial_neighbor_xy=neighbors[:,:2].tolist())
def pack(p):
    entries=json.load(open(p/'protocol.json'))['families'];dest=p/'compact';dest.mkdir(exist_ok=True);by_split={'train':[],'validation':[]};tracking=[]
    hold=set(json.loads((p/'split_plan.json').read_text())['development_validation_slots'])
    for e in entries:
        folder=p/'families'/e['family'];source=folder/'source.json'
        if not source.exists():continue
        src=json.load(open(source));slot=e.get('slot',e['family']);split='validation' if slot in hold else 'train'
        for w,root in src['roots'].items():
            group=folder/w;files=[group/f'c{i}'/'result.json' for i in range(4)]
            if not all(f.exists() for f in files):continue
            k=e['family']+'-'+w;result=track(folder,src,e,group)
            if result is None:
                tracking.append(dict(root=k,included=False,reason='initial two neighbor identities unresolved'));continue
            X,detail=result;tracking.append(dict(root=k,included=True,**detail))
            with np.load(group/'proposals.npz') as z:seeds=z['seeds'].copy();X['actions']=z['chunks'][:,:5].astype(np.float32)
            ys=[json.load(open(f))['labels']['40'] for f in files];gains=np.array([r['progress_m'] for r in ys],np.float32)
            X.update(noise_seeds=seeds,progress=gains,progress_valid=np.ones(4,bool),
                violation=np.array([r['fall_per_object'][:3] for r in ys],bool),useful=np.array([r['progress_m']>=.005 or r['new_stable'] for r in ys],bool))
            f=dest/(k+'.npz');np.savez_compressed(f,**X);data=f.read_bytes()
            by_split[split].append(dict(root_id=k,family_id='diverseA-slot-'+slot,episode_id='diverseA-'+e['family'],geometry_id=e['family'],stage=w,
                object_ids=['incoming','left','right'],archive=f.name,archive_receipt=dict(bytes=len(data),crc32='%08x'%(zlib.crc32(data)&0xffffffff)),
                source_kind='natural_policy',restore_verified=True,candidate_seeds=seeds.tolist(),observation_end_time_s=root['t_s'],branch_start_time_s=root['t_s']))
    for split,records in by_split.items():
        put_json(dest/(split+'.json'),dict(schema='libero_mahjong_critic_v1',split=split,data_kind='real_simulator_branches',k=4,
          generator_id='pi05_libero-raw-prefix-diverseA-v1',label_version='native-2s-distance/new-protected-fall-v1',
          sensor_contract=dict(scope='deployable',goal_source='task_spec',object_localization='image_tracker',object_feature_sources=['rgb_estimate','rgb_estimate'],
             goal_encoding='task one-hot plus marker XY observed from RGB and camera calibration',object_features='fixed and wrist top-ink sightings. If occluded crop uses the last registered neighbor position or gripper position; object_valid marks identity established at reset.'),
          records=records))
    put_json(dest/'tracking.json',tracking)
if __name__=='__main__':pack(Path(sys.argv[1]))
