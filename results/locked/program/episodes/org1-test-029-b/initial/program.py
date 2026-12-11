import numpy as np
import math

phase = 0
age = 0
tries = 0
P = None
norm = np.linalg.norm

def ray(s, name, uv):
    cam = s['cameras'][name]
    f = 384.0 / math.tan(math.radians(cam['fov_deg']) / 2)
    a = np.array(cam['R']) @ np.array([(383.5-uv[0])/f,
                                        (383.5-uv[1])/f, -1.])
    return np.array(cam['origin']), a

def stereo(s, uv, ab):
    o, a = ray(s, 'fixed', uv)
    q, b = ray(s, 'wrist', ab)
    t = np.linalg.pinv(np.column_stack((a, -b))) @ (q-o)
    return (o+t[0]*a+q+t[1]*b)*0.5

def initialize(s):
    global P
    loose = stereo(s, (413,420.4), (335,287.4))
    one = stereo(s, (495.4,511), (209.8,71.2))
    five = stereo(s, (571.8,515.4), (92,62.1))
    z = s['table'][2]
    h = np.clip(np.median([loose[2],one[2],five[2]])-z, .031, .054)
    # Long-edge direction from the sloped white top in the wrist view.
    o,a = ray(s,'wrist',(311,275))
    _,b = ray(s,'wrist',(356,270))
    long = (b*((z+h-o[2])/b[2])-a*((z+h-o[2])/a[2]))[:2]
    n = np.array([long[1],-long[0]])
    n = n/norm(n)
    line = one[:2]-five[:2]
    m = np.array([line[1],-line[0]])/norm(line)
    if n[0]<0: n=-n
    if m[0]<0: m=-m
    P = dict(src=loose[:2].copy(), dst=(one[:2]+five[:2])*.5,
             outside=five[:2]-.045*line/norm(line), n=n, m=m,
             low=z+.60*h, high=z+.154, z=z, h=h, offset=0.)

def rotation(s, n):
    x,y,z,w = s['quat']
    down = np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    tilt = np.cross(down, np.array([0.,0.,-1.]))
    axis = np.array(s['pads'][1])-np.array(s['pads'][0])
    yaw = math.atan2(axis[0]*n[1]-axis[1]*n[0],
                     axis[0]*n[0]+axis[1]*n[1])
    r = .65*tilt
    r[2] = .65*yaw
    return r*min(1., .075/max(.00001,norm(r))), abs(yaw)+norm(tilt)

def advance(k):
    global phase, age
    phase = k
    age = 0

def act(s, fixed, wrist):
    global phase, age, tries
    if P is None:
        initialize(s)
    age += 1
    p = np.array(s['tcp'])
    src,dst,hi,lo = P['src'],P['dst'],P['high'],P['low']
    n = P['n'] if phase < 6 or phase in (30,31) else P['m']
    r, angular = rotation(s,n)
    if phase >= 10:
        r = np.zeros(3)
    def cmd(xy,z,g,tag=''):
        goal = np.array([xy[0],xy[1],z])
        d = goal-p
        c = dict(delta=d*min(1., .011/max(.00001,norm(d))),rot=r,grip=g)
        if tag:
            c['intent']=tag
        return c
    def near(xy,z,tol):
        return norm(p[:2]-xy)<tol and abs(p[2]-z)<tol
    if phase == 0:
        c = cmd(src,hi,-1,'begin:pick' if age==1 else '')
        if near(src,hi,.003) and angular<.035 and s['width']>.077:
            advance(1)
    elif phase == 1:
        c = cmd(src,lo,-1)
        if near(src,lo,.0018):
            P['catchz']=p[2]
            advance(2)
    elif phase == 2:
        c = cmd(src,lo,1)
        if age>=18:
            if s['width']<.013:
                advance(30)
            else:
                P['catchz']=p[2]
                advance(3)
    elif phase == 3:
        c = cmd(src,hi,1)
        if s['width']<.013:
            advance(30)
        elif near(src,hi,.003):
            c['intent']='end:pick'
            advance(6)
    elif phase == 30:
        c=cmd(p[:2],p[2],-1,'end:pick' if age==1 else '')
        if age>=12:
            advance(31)
    elif phase == 31:
        c=cmd(src,hi,-1)
        if near(src,hi,.004):
            tries+=1
            if tries>=3:
                return dict(done=True)
            # Reacquire visible top near the last source in the fixed image.
            cam=s['cameras']['fixed']
            orig=np.array(cam['origin'])
            R=np.array(cam['R'])
            point=np.array([src[0],src[1],P['z']+P['h']])
            local=R.T@(point-orig)
            f=128/math.tan(math.radians(cam['fov_deg'])/2)
            uv=127.5+f*local[:2]/local[2]
            v,u=np.indices((256,256))
            im=fixed.astype(float)
            mask=((u-uv[0])**2+(v-uv[1])**2<9**2)&(im[:,:,1]>1.5*im[:,:,0])&(im[:,:,1]>im[:,:,2]*1.12)
            if mask.any():
                o,a=ray(s,'fixed',(3*u[mask].mean()+1,3*v[mask].mean()+1))
                back=o+a*((point[2]-o[2])/a[2])
                P['src']=back[:2]+.008*P['n']
            advance(0)
    elif phase == 6:
        # Traverse laterally on the source side before crossing the row.
        via=np.array([src[0],P['outside'][1]])
        c=cmd(via,hi,1,'begin:insert' if age==1 else '')
        if near(via,hi,.004) and angular<.04:
            advance(7)
    elif phase == 7:
        c=cmd(P['outside'],hi,1)
        if near(P['outside'],hi,.004):
            advance(8)
    elif phase == 8:
        c=cmd(dst,hi,1)
        if near(dst,hi,.0017) and angular<.03:
            advance(9)
    elif phase == 9:
        # Slow the terminal descent; do not drive the tile into the table.
        seat=P['catchz']
        c=cmd(dst,max(seat,p[2]-(.003 if p[2]<seat+.025 else .010)),1)
        if near(dst,seat,.0013) or (age>55 and near(dst,seat,.004)):
            P['release']=p.copy()
            c['intent']='end:insert'
            advance(10)
    elif phase == 10:
        q=P['release']
        c=cmd(q[:2],q[2],-1,'begin:withdraw' if age==1 else '')
        if s['width']>=.083 or (age>25 and s['width']>.079):
            advance(11)
    elif phase == 11:
        xy=P['release'][:2]
        c=cmd(xy,hi+.035,-1)
        if near(xy,hi+.035,.004):
            advance(12)
    elif phase == 12:
        c=cmd(P['release'][:2],hi+.035,-1)
        if age>=22:
            c['intent']='end:withdraw'
            advance(13)
    else:
        return dict(done=True)
    if age>145 or s['step']>=975:
        return dict(done=True)
    return c
