"""Explicit grasp-point hints on the frozen policy's public image and language inputs."""
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw


CUE_CONDITIONS = ('vlm_text', 'vlm_mark')


def copy_matched_point(source_root, layout, observation, output, source_condition='vlm'):
    if source_condition not in ('vlm','vlm_xy'):
        raise ValueError('Unknown source acquisition condition')
    sources=[]
    for path in (source_root/'episodes').glob('shared-'+source_condition+'-'+layout+'-*/result.json'):
        completed=json.loads(path.read_text())['status'] in ('SUCCESS','FAILED')
        has_point=(path.parent/'point_response_raw.json').is_file()
        can_match=(path.parent/'handoff.json').is_file() or source_condition=='vlm_xy'
        if completed and has_point and can_match:
            sources.append(path.parent)
    if len(sources)!=1:
        raise ValueError('Expected exactly one completed session-point handoff')
    source=sources[0]
    # Source image and reply are sealed; the control experiment cannot re-point.
    raw=np.asarray(Image.open(source/'point_native_raw.png'))
    np.testing.assert_array_equal(raw,observation['agentview_image'])
    for name in ('point_native_raw.png','point_native_display.png','point_input.png','point_request.json','point_response_raw.json'):
        shutil.copyfile(source/name,output/name)
    return source,json.loads((source/'point_response_raw.json').read_text())


def verify_shared_handoff(source, observation, current_state, time_s):
    record=json.loads((source/'decisions/000000.json').read_text())
    if abs(record['sim_seconds']-time_s)>1e-7:
        raise ValueError('Handoff time differs from the unmarked control')
    with np.load(source/'decisions/000000.npz',allow_pickle=False) as reference:
        np.testing.assert_array_equal(current_state,reference['sim_state'])
        for key in ('observation/image','observation/wrist_image','observation/state'):
            np.testing.assert_array_equal(observation[key],reference['policy_obs/'+key])


def apply_cue(observation, condition, point, protocol):
    if condition not in CUE_CONDITIONS or point.get('visible') is not True:
        raise ValueError('A visible, sealed point and a registered cue condition are required')
    uv=np.array([point['u'],point['v']],float)
    if not np.isfinite(uv).all() or (uv<0).any() or (uv>767).any():
        raise ValueError('Point is outside the presented image')
    out=dict(observation)
    if condition=='vlm_text':
        x,y=np.rint(100*(uv+.5)/768).astype(int)
        out['prompt']=protocol['cue_text_template'].format(x=x,y=y)
        return out
    rgb=observation['observation/image']
    if rgb.shape!=(224,224,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected the actual display-oriented 224 px policy input')
    # Both are uncropped views of the same square image, in the same orientation.
    x,y=np.rint((uv+.5)*224/768-.5).astype(int)
    props=protocol['cue_mark']
    radius=props['radius_at_policy_224_px']
    picture=Image.fromarray(rgb.copy())
    ImageDraw.Draw(picture).ellipse((x-radius,y-radius,x+radius,y+radius),
                                   outline=tuple(props['color_rgb']),width=props['line_width_px'])
    out['observation/image']=np.asarray(picture,dtype=np.uint8).copy()
    out['prompt']=protocol['cue_mark_prompt']
    return out


def store_handoff_view(output, plain, cued):
    for name,rgb in [('policy_fixed_original.png',plain['observation/image']),
                     ('policy_fixed_received.png',cued['observation/image']),
                     ('policy_wrist_received.png',cued['observation/wrist_image'])]:
        Image.fromarray(rgb).save(output/name)
