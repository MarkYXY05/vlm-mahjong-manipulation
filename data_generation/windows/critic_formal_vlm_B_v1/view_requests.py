"""Display actual sealed camera questions in a grid. No simulation or label access."""
from pathlib import Path
import sys,json,math
from PIL import Image,ImageDraw
p=Path(sys.argv[1]);kind=sys.argv[2];scratch=Path(sys.argv[3]);scratch.mkdir(exist_ok=True)
jobs=[]
for f in sorted((p/'inbox').glob('*/question.txt')):
    if (f.parent/'response.json').exists():continue
    q=f.read_text()
    k='semantic' if 'phase' in q else ('pick' if 'incoming upright' in q else 'target')
    if k==kind:jobs.append(f.parent)
jobs=jobs[:int(sys.argv[4]) if len(sys.argv)>4 else 16]
if not jobs:sys.exit(0)
crop={'pick':(0,0,768,768),'target':(0,0,768,768),'semantic':(0,0,768,816)}[kind]
if len(sys.argv)>5:crop=tuple(map(int,sys.argv[5].split(',')))
w,h=crop[2]-crop[0],crop[3]-crop[1];fac=1 if w<=450 else 2
if kind=='semantic' and len(jobs)>6:fac=3
iw,ih=w//fac,h//fac;columns=min(len(jobs),4 if w<=450 or kind=='semantic' else 3);pad=26
canvas=Image.new('RGB',(columns*(iw+pad),math.ceil(len(jobs)/columns)*(ih+pad)),(26,27,30));dt=ImageDraw.Draw(canvas)
for i,req in enumerate(jobs):
    x=(i%columns)*(iw+pad);y=(i//columns)*(ih+pad)
    a=Image.open(req/'image.png').convert('RGB').crop(crop).resize((iw,ih));canvas.paste(a,(x+pad,y+pad))
    dt.text((x+2,y+3),str(i)+(' / '+('beside' if 'beside the protected row' in (req/'question.txt').read_text() else 'gap') if kind=='semantic' else ''),fill='white')
    if kind!='semantic':
        for j in range((crop[0]+29)//30*30,crop[2],30 if fac==1 else 60):
            xp=x+pad+(j-crop[0])//fac;dt.line((xp,y+pad-5,xp,y+pad-1),fill='yellow');dt.text((xp-7,y+6),str(j),fill='white')
        for j in range((crop[1]+29)//30*30,crop[3],30 if fac==1 else 60):
            yp=y+pad+(j-crop[1])//fac;dt.line((x+pad-4,yp,x+pad,yp),fill='yellow');dt.text((x,yp-4),str(j),fill='white')
canvas.save(scratch/(kind+'.jpg'),quality=95);(scratch/(kind+'.json')).write_text(json.dumps([j.name for j in jobs]))
print(kind,len(jobs))
