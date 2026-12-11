"""Seal the actual reset image used by the original visual pickup interface."""
from pathlib import Path
import os,sys,json,uuid
from PIL import Image
from layouts import P
from row_scene import make
from interfaces import PICK
from shared_pick import display_rgb
from policy_io import SETTLE_ACTION

def run(e):
    folder=P/"sealed_points"/e["family"];folder.mkdir(parents=True,exist_ok=True)
    if (folder/"request.json").exists():return
    env,_=make(e,P)
    try:
        obs=env.reset()
        for _ in range(12):obs,*_=env.step(SETTLE_ACTION.tolist())
        req=P/"inbox"/uuid.uuid4().hex;req.mkdir()
        Image.fromarray(display_rgb(obs)).resize((768,768),Image.NEAREST).save(req/"image.png")
        (folder/"request.json").write_text(json.dumps({"id":req.name})+"\n");(req/"question.txt").write_text(PICK)
    finally:env.close()
if __name__=="__main__":
    es=json.loads((P/"protocol.json").read_text())["families"]
    run(next(e for e in es if e["family"]==sys.argv[1]))
