"""Visual centers of natural tile tops, with the session's issued pickup pixel as calibration."""
import numpy as np
from scipy.ndimage import label,find_objects
from shared_pick import pixel_at_top,ApproachConfig,PointUnavailable

def components(rgb,calibration_rgb):
    a=rgb.astype(np.float32);r,g,b=a.transpose(2,0,1);base=np.maximum(g,1)
    # Chromaticity of the unmarked horizontal ceramic face sampled from the visual pickup click.
    target=np.asarray(calibration_rgb,float);g0=max(target[1],1)
    close=(abs((r-g)/base-(target[0]-target[1])/g0)<.021)&(abs((g-b)/base-(target[1]-target[2])/g0)<.032)
    mask=close&(g>72)&(g<254)
    groups,n=label(mask);out=[]
    for ident,sl in enumerate(find_objects(groups),1):
        if not sl:continue
        sy,sx=sl;h=sy.stop-sy.start;w=sx.stop-sx.start
        if w<3 or h<2 or w>160 or h>150:continue
        yy,xx=np.where(groups[sl]==ident)
        if len(xx)<5 or len(xx)<w*h*.28:continue
        top=yy<=np.quantile(yy,.32)
        out.append((float(sx.start+xx[top].mean()),float(sy.start+yy[top].mean()),len(xx)))
    return out
def project(pt,cal,height):
    return pixel_at_top(dict(visible=True,u=(pt[0]+.5)*3-.5,v=(pt[1]+.5)*3-.5),cal,height,ApproachConfig())
