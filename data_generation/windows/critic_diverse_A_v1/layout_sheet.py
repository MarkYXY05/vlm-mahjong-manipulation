import json,sys
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(sys.argv[1]);es=json.load(open(p/'protocol.json'))['families']
selected=[e for e in es if json.load(open(p/'families'/e['family']/'source.json'))['roots']]
im=Image.new('RGB',(6*256,((len(selected)+5)//6)*284),'#19252a');d=ImageDraw.Draw(im)
for i,e in enumerate(sorted(selected,key=lambda v:v.get('slot',v['family']))):
    x,y=i%6*256,(i//6)*284
    with Image.open(p/'families'/e['family']/'initial.png') as pic:im.paste(pic,(x,y))
    d.text((x+4,y+263),f"{e['family']} {e['task']} | {e['gap_mm']} mm | {e['background_count']} extra",fill='white')
im.save(p/'LAYOUTS.jpg',quality=92)
