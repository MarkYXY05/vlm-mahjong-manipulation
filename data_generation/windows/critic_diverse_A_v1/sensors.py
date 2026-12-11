import numpy as np
from scipy.ndimage import label,find_objects
from shared_pick import pixel_at_top,ApproachConfig,PointUnavailable

def components(rgb,ink):
    r,g,b=rgb.astype(float).transpose(2,0,1)
    mask=(r>1.5*g+10)&(b>1.5*g+10)&(r>55)&(b>50) if ink else (b>r*1.23)&(g>r*1.17)&(g>60)
    lab,_=label(mask);result=[]
    for k,sl in enumerate(find_objects(lab),1):
        if sl is None:continue
        y,x=np.where(lab[sl]==k)
        if len(x)<2:continue
        result.append((float(x.mean()+sl[1].start),float(y.mean()+sl[0].start),len(x)))
    return result
def project(pt,cal,height):
    return pixel_at_top({'visible':True,'u':(pt[0]+.5)*3-.5,'v':(pt[1]+.5)*3-.5},cal,height,ApproachConfig())
def locate(rgb,cal):
    points=[]
    for pt in components(rgb,True):
        try:w=project(pt,cal,.04)
        except PointUnavailable:continue
        if w[1]<-.075:points.append((pt,w))
    if len(points)!=1:raise PointUnavailable('ambiguous loose tile in pickup zone')
    blue=components(rgb,False)
    if not blue or max(v[2] for v in blue)<35:raise PointUnavailable('blue marker obscured')
    bp=max(blue,key=lambda x:x[2]);return points[0][1],project(bp,cal,0),dict(tile=points[0][0],marker=bp)
