"""Conservative RGB association around visual estimates; no blue marker or object truth."""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation

from slot_vision import OBJECT_IDS, ANCHORS, project_world

VIEWS = ('agentview_image','robot0_eye_in_hand_image')


def _components(image):
    rgb=np.asarray(image,dtype=np.int16)
    r,g,b=np.moveaxis(rgb,2,0)
    # The deployed v1 ivory appearance test, without its blue-region search.
    mask=(r>=g-1)&(r-g<np.maximum(3,r*.02))&(b<r*.943)&(b>r*.885)&(r>42)
    labels,n=ndimage.label(mask,np.ones((3,3),bool))
    counts=np.bincount(labels.ravel())
    return [[s[1].start,s[0].start,s[1].stop,s[0].stop]
            for i,s in enumerate(ndimage.find_objects(labels),1)
            if s is not None and counts[i]>=6 and s[1].stop-s[1].start>=3 and s[0].stop-s[0].start>=2]


def associate(image, expected_pixels, max_distance=12., ambiguity_margin=2.):
    """Reject ambiguous/merged components; never assign one blob to two objects."""
    boxes=_components(image); choices=[]
    h,w=image.shape[:2]
    for point in expected_pixels:
        if point is None or not np.isfinite(point).all() or not (0<=point[0]<w and 0<=point[1]<h):
            choices.append(None);continue
        u,v=point; scores=[]
        for index,(x0,y0,x1,y1) in enumerate(boxes):
            dx=max(x0-u,0,u-(x1-1));dy=max(y0-v,0,v-(y1-1))
            distance=float(np.hypot(dx,dy))
            if distance<=max_distance:
                scores.append((distance+.01*np.hypot(u-(x0+x1-1)/2,v-(y0+y1-1)/2),index))
        scores.sort()
        choices.append(None if not scores or (len(scores)>1 and scores[1][0]-scores[0][0]<ambiguity_margin) else scores[0][1])
    return [None if i is None or choices.count(i)>1 else boxes[i] for i in choices]


def crop(image, box):
    if box is None:return np.zeros((3,64,64),np.uint8)
    x0,y0,x1,y1=box;h,w=image.shape[:2]
    pad=max(2,int(.12*max(x1-x0,y1-y0)))
    im=Image.fromarray(image).crop((max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)))
    scale=64/max(im.size)
    im=im.resize(tuple(max(1,round(v*scale)) for v in im.size),Image.Resampling.BILINEAR if hasattr(Image,'Resampling') else Image.BILINEAR)
    board=Image.new('RGB',(64,64));board.paste(im,((64-im.width)//2,(64-im.height)//2))
    return np.asarray(board).transpose(2,0,1)


def capture_wrist_rig(env, observation):
    """Read only camera/robot calibration, never tile bodies or task target geometry."""
    sim=env.sim;camera=sim.model.camera_name2id('robot0_eye_in_hand')
    rot=Rotation.from_quat(observation['robot0_eef_quat']).as_matrix()
    camera_rot=sim.data.cam_xmat[camera].reshape(3,3)
    return dict(camera_to_eef=(rot.T@camera_rot).tolist(),
                camera_xyz_in_eef=(rot.T@(sim.data.cam_xpos[camera]-observation['robot0_eef_pos'])).tolist(),
                vertical_fov_deg=float(sim.model.cam_fovy[camera]),image_hw=[256,256],
                source='fixed hand-eye rig measured from camera and native robot proprioception only')


def _wrist_camera(rig, obs):
    rot=Rotation.from_quat(obs['robot0_eef_quat']).as_matrix()
    return dict(camera_xyz=(np.asarray(obs['robot0_eef_pos'])+rot@rig['camera_xyz_in_eef']).tolist(),
                camera_to_world=(rot@rig['camera_to_eef']).tolist(),
                vertical_fov_deg=rig['vertical_fov_deg'],image_hw=rig['image_hw'])


def track_history(history, localization, calibration, wrist_rig=None):
    """Return [H,5,2] visible masks and crops; absent wrist rig means front-only.

    Fixed-camera anchors are associated near the reset VLM estimates. Incoming
    association may use its preceding visible box or the observed hand region.
    Neither a projection nor a previous box is itself evidence of visibility.
    """
    anchors=[localization['anchor_top_world_estimates'][name] for name in ANCHORS]
    incoming=localization['incoming_top_world_estimate']
    expected=[project_world(point,calibration) if point is not None else None for point in [incoming]+anchors]
    all_crops=[];all_visible=[];all_boxes=[];previous_incoming=None
    for obs in history:
        images=[np.ascontiguousarray(obs[name][::-1,::-1]) for name in VIEWS]
        if any(im.shape!=(256,256,3) or im.dtype!=np.uint8 for im in images):
            raise ValueError('Expected two native 256x256 uint8 images')
        points=list(expected)
        if previous_incoming is not None:
            x0,y0,x1,y1=previous_incoming;points[0]=np.array([(x0+x1-1)/2,(y0+y1-1)/2])
        fixed=associate(images[0],points)
        hand=project_world(obs['robot0_eef_pos'],calibration)
        hand_boxes=associate(images[0],[hand]+points[1:],max_distance=28.)
        if fixed[0] is None:
            fixed[0]=hand_boxes[0]
        elif hand_boxes[0] is not None and fixed[0]!=hand_boxes[0]:
            fixed[0]=None  # Initial loose location and current hand are ambiguous.
        if fixed[0] in fixed[1:]:fixed[0]=None
        previous_incoming=fixed[0]
        wrist=[None]*5
        if wrist_rig is not None:
            camera=_wrist_camera(wrist_rig,obs)
            # An approximate incoming hand-region proposal still needs unique
            # RGB evidence. Occluded/merged/absent evidence gives a zero crop.
            estimates=[obs['robot0_eef_pos']]+anchors
            wrist_points=[project_world(point,camera) if point is not None else None for point in estimates]
            wrist=associate(images[1],wrist_points,max_distance=18.)
        view_boxes=[fixed,wrist]
        all_crops.append([[crop(images[v],view_boxes[v][j]) for v in range(2)] for j in range(5)])
        all_visible.append([[view_boxes[v][j] is not None for v in range(2)] for j in range(5)])
        all_boxes.append([[view_boxes[v][j] for v in range(2)] for j in range(5)])
    return dict(object_rgb=np.asarray(all_crops,np.uint8),object_visible=np.asarray(all_visible,bool),
                boxes_xyxy=all_boxes,object_ids=list(OBJECT_IDS),views=list(VIEWS),
                mode='front_only' if wrist_rig is None else 'calibrated_wrist_unique_rgb_association',
                sensor_source='RGB ivory components, VLM anchor estimates, camera calibration and robot proprioception')
