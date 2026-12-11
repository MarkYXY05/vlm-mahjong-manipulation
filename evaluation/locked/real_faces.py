"""Single-sided, ivory/green mahjong visuals on the registered collision geometry."""
import argparse
import copy
from pathlib import Path
from xml.etree import ElementTree as ET

IVORY = '.95 .94 .86 1'
GREEN = '.035 .32 .18 1'
BLUE = '.055 .14 .35 1'
RED = '.65 .055 .065 1'
BACK = '.06 .39 .27 1'
PATTERNS = {
    1: [(0, 0)], 2: [(0, 1), (0, -1)], 3: [(-1, 1), (0, 0), (1, -1)],
    4: [(-1, 1), (1, 1), (-1, -1), (1, -1)],
    5: [(-1, 1), (1, 1), (0, 0), (-1, -1), (1, -1)],
    6: [(-1, 1), (1, 1), (-1, 0), (1, 0), (-1, -1), (1, -1)]}
SPATIAL_FACES = {'incoming':'dot3','a_left':'dot2','a_right':'bamboo4',
                 'b_left':'dot2','b_right':'bamboo4'}

def style_entry(entry):
    """A/B orders on a board always get the same physical inventory and faces."""
    entry=copy.deepcopy(entry)
    entry['faces']={k:SPATIAL_FACES[k] if v=='neutral' and k in SPATIAL_FACES else v
                    for k,v in entry['faces'].items()}
    return entry

def vector(*v):
    return ' '.join(format(value,'.7f') for value in v)

def write_set(template,destination):
    destination.mkdir(parents=True,exist_ok=True)
    for suit in ('dot','bamboo'):
        for n,slots in PATTERNS.items():
            xml=ET.parse(str(template))
            body=xml.find('.//body[@name="object"]')
            for g in list(body):
                if g.get('name') not in ('collision','ivory_visual'):
                    body.remove(g)
            def geom(name,kind,color,**attr):
                ET.SubElement(body,'geom',dict(name=name,type=kind,rgba=color,mass='0',
                              group='1',contype='0',conaffinity='0',**attr))
            geom('jade_back','box',BACK,pos='-.00805 0 0',size='.00202 .01502 .02002')
            def disk(name,y,z,radius,color,x):
                geom(name,'cylinder',color,pos=vector(x,y,z),quat='.70710678 0 .70710678 0',
                     size=vector(radius,.000025))
            def line(name,y1,z1,y2,z2,r,color):
                geom(name,'capsule',color,fromto=vector(.01013,y1,z1,.01013,y2,z2),size=vector(r))
            if suit=='bamboo' and n==1:
                # Traditional one-bamboo bird, in profile with a red crest and long blue tail.
                geom('body','ellipsoid',GREEN,pos='.0102 0 -.001',size='.00022 .0052 .0076')
                disk('head',-.0023,.0073,.0038,GREEN,.01025)
                line('crest',-.0028,.0106,.0009,.0135,.0011,RED)
                line('beak',-.005,.0077,-.008,.0067,.00085,BLUE)
                disk('eye',-.0033,.0081,.00075,IVORY,.01045)
                line('tail',.002,-.005,.0074,-.013,.0015,BLUE)
                line('wing',-.0006,.0024,.0034,-.003,.0012,BLUE)
            else:
                for i,(cx,cy) in enumerate(slots):
                    y,z=-cx*.0064,cy*.0102
                    if suit=='dot':
                        radius=.009 if n==1 else .00415
                        color=(GREEN,BLUE,RED)[i%3] if n in (3,5) else GREEN if n in (1,2) else BLUE if cy>=0 else RED
                        disk('rim'+str(i),y,z,radius,color,.01008)
                        disk('ring'+str(i),y,z,radius*.64,IVORY,.01015)
                        disk('core'+str(i),y,z,radius*.37,RED if n==1 else color,.01022)
                    else:
                        color=RED if n==5 and i==2 else GREEN
                        line('stem'+str(i),y,z-.0033,y,z+.0033,.0013,color)
                        for j,dz in enumerate((-.0032,0,.0032)):
                            line('joint%d_%d'%(i,j),y-.00097,z+dz,y+.00097,z+dz,.00074,color)
            xml.write(str(destination/(suit+str(n)+'.xml')),encoding='unicode')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('template',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();write_set(a.template,a.out)
