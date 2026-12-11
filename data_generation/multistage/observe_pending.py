"""Display live, anonymous visual questions to the observing session."""
import json
from pathlib import Path
from PIL import Image,ImageDraw
import sys

root=Path(sys.argv[1]); pending=[]
for question in sorted((root/'observer').glob('*/question.txt'),key=lambda p:p.stat().st_mtime):
    d=question.parent
    if not (d/'response.json').exists() and (d/'image.png').exists():pending.append(d)
for start in range(0,len(pending),4):
    group=pending[start:start+4]; canvas=Image.new('RGB',(768*len(group),540),'white')
    draw=ImageDraw.Draw(canvas)
    for i,d in enumerate(group):
        x=i*768;q=(d/'question.txt').read_text()
        is_pointer='selected_pair' in q
        im=Image.open(d/'image.png').convert('RGB')
        if is_pointer: im=im.crop((0,280,768,650))
        else: im=im.crop((0,408,768,816))
        canvas.paste(im,(x,75))
        short=q.split('Inspect visible evidence')[0] if not is_pointer else q.split('Instruction:')[-1]
        lines=[short[i:i+96] for i in range(0,min(len(short),352),96)]
        draw.multiline_text((x+4,2),d.name[:9]+' '+('POINTS' if is_pointer else 'STAGE')+'\n'+'\n'.join(lines),fill='black')
        summary=' '.join(short.split())[:360]
        print(d.name[:9],('points' if is_pointer else 'stage'),summary)
    canvas.save(root/('pending_%s.jpg'%start),quality=95)
