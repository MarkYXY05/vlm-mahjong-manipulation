"""Seal original fixed-camera pickup requests for independent visual review before GPU use."""
import json,uuid,time,sys
from pathlib import Path
import numpy as np
from PIL import Image
from shared_pick import display_rgb,current_session_point,PointUnavailable
from gap_development import PICK_QUESTION
from scene import make
from policy_io import SETTLE_ACTION
from withdrawal_roots import put_json

PICK=PICK_QUESTION+' The incoming tile is in the foreground pickup area.'
def freeze(p,case):
    e=next(e for e in json.loads((p/'protocol.json').read_text())['families'] if e['family']==case)
    location=p/'sealed_points'/case
    if (location/'request.json').is_file():return
    exist=p/'families'/case/'point_incoming'/'point_request.json'
    if exist.is_file():return
    env,_=make(e,p)
    try:
        obs=env.reset()
        for _ in range(10):obs,*_=env.step(SETTLE_ACTION.tolist())
        native=Image.fromarray(display_rgb(obs));loc=p/'inbox'/uuid.uuid4().hex;loc.mkdir()
        native.resize((768,768),Image.NEAREST).save(loc/'image.png')
        location.mkdir(parents=True,exist_ok=True);put_json(location/'request.json',dict(id=loc.name))
        (loc/'question.txt').write_text(PICK)
    finally:env.close()
def obtain(obs,p,case,dst):
    f=p/'sealed_points'/case/'request.json'
    if not f.exists():return current_session_point(obs,p/'inbox',dst,question=PICK)
    token=json.loads(f.read_text())['id'];r=p/'inbox'/token
    native=Image.fromarray(display_rgb(obs));disp=native.resize((768,768),Image.NEAREST)
    np.testing.assert_array_equal(disp,Image.open(r/'image.png'));assert (r/'question.txt').read_text()==PICK
    native.save(dst/'point_native_display.png');Image.fromarray(obs['agentview_image']).save(dst/'point_native_raw.png');disp.save(dst/'point_input.png')
    put_json(dst/'point_request.json',dict(id=token,prompt=PICK,provider='current Codex multimodal session',replayed_native_pixels_exact=True))
    limit=time.monotonic()+1500
    while not (r/'response.json').exists() and time.monotonic()<limit:time.sleep(.5)
    if not (r/'response.json').is_file():raise PointUnavailable('observer_timeout')
    raw=(r/'response.json').read_text();(dst/'point_response_raw.json').write_text(raw);return json.loads(raw)
if __name__=='__main__':
    for case in sys.argv[2:]:freeze(Path(sys.argv[1]),case)
