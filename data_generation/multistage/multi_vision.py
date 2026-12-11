"""Stage instruction and calibrated display-space contact marks for numbered tile orders."""
import json
from pathlib import Path
import time
from PIL import Image, ImageDraw
import numpy as np
import semantic_instruction

STAGES={'open','pick','insert','compact','withdraw','inspect','done'}


def request_stage(out, folder, history, entry, current_stage, physical_summary=None):
    history=list(history)
    older,now=[semantic_instruction.views(x) for x in (history[0],history[-1])]
    panel=semantic_instruction.sheet(older,now)
    folder=Path(folder)
    instruction=entry['language']
    q=(f'Order: {instruction}\nCurrent phase or preceding action: {current_stage}. '
       'Inspect visible evidence. Images are earlier/now in rows, fixed/wrist in columns. '
       'Use displayed left-to-right a_left,a_right and b_left,b_right for the two pairs, and incoming for the loose tile. '
       'Read the visible digits. Select whether to open space, pick, insert, compact, withdraw, inspect, or finish. '
       'For open or compact select a legal moving tile, accessible pad contact and direction. You can side-push or grasp and translate. '
       'If the fingers cannot enter a gap, consider an accessible broad-face pinch. Use only what is visible. '
       'When a face or point cannot be identified, request inspection or abstain. '
       'Reply JSON with stage (open/pick/insert/compact/withdraw/inspect/done), prompt (English motor instruction), '
       'target_instances, allowed_move, protected (lists of names), contact (object or null), direction (object or null), '
       'stop (string) and evidence (string). Contact uses view fixed or wrist and u,v from 0 to 767 '
       'in that single current image, with origin at its top left. Direction uses du,dv in that same image. '
       'A contact mark, when supplied, is a red cross; its arrow points along the requested motion. '
       'Never mark through an occluded surface.')
    raw_path=folder/'response_raw.json'
    if not raw_path.exists():
        semantic_instruction.QUESTION=q
        req=semantic_instruction.prepare(panel,Path(out),folder)
        end=time.monotonic()+900
        while not (req/'response.json').is_file():
            if time.monotonic()>end:raise TimeoutError('stage observer timeout')
            time.sleep(.2)
        raw_path.write_bytes((req/'response.json').read_bytes())
    answer=json.loads(raw_path.read_text())
    if answer['stage'] not in STAGES or not answer['prompt'].strip():
        raise ValueError('Invalid stage or instruction')
    for k in ('target_instances','allowed_move','protected'):
        if not isinstance(answer[k],list):raise ValueError('Expected instance list '+k)
    c=answer['contact']
    if c is not None and (c.get('view') not in ('fixed','wrist') or
                          any(not 0<=float(c[k])<=767 for k in ('u','v'))):
        raise ValueError('Contact outside displayed source view')
    return answer


def mark_at_query(observation,answer):
    """Render a current-frame annotation. Do not redisplay stale wrist pixels after moving."""
    contact=answer.get('contact')
    if contact is None:return observation
    key='agentview_image' if contact['view']=='fixed' else 'robot0_eye_in_hand_image'
    im=Image.fromarray(observation[key][::-1,::-1].copy());w,h=im.size
    xy=((contact['u']+.5)*w/768-.5,(contact['v']+.5)*h/768-.5)
    x,y=xy;draw=ImageDraw.Draw(im);red=(240,46,44)
    draw.line((x-3,y,x+3,y),fill=red,width=1);draw.line((x,y-3,x,y+3),fill=red,width=1)
    d=answer.get('direction')
    if d:
        dx,dy=d['du']*w/768,d['dv']*h/768
        length=np.hypot(dx,dy)
        if length>1:
            ex,ey=x+dx,y+dy
            draw.line((x,y,ex,ey),fill=red,width=1)
            ux,uy=dx/length,dy/length
            draw.polygon([(ex,ey),(ex-4*ux+2*uy,ey-4*uy-2*ux),
                          (ex-4*ux-2*uy,ey-4*uy+2*ux)],fill=red)
    return dict(observation,**{key:np.asarray(im)[::-1,::-1].copy()})
