import numpy as np
import math

plan = []
idx = 0
age = 0
stable = 0
failed = False
escape = None

def ray(cam, u, v):
    f = 384.0 / math.tan(math.radians(cam['fov_deg']) / 2)
    d = np.array(cam['R']) @ np.array([(383.5-u)/f, (383.5-v)/f, -1.])
    return np.array(cam['origin']), d

def top(s, a, b):
    o, d = ray(s['cameras']['fixed'], *a)
    p, e = ray(s['cameras']['wrist'], *b)
    t = np.linalg.pinv(np.column_stack((d, -e))) @ (p-o)
    return (o+d*t[0]+p+e*t[1])*.5

def onplane(cam, uv, z):
    p, e = ray(cam, *uv)
    return p + e*((z-p[2])/e[2])

def at(p, z):
    return np.array([p[0], p[1], z])

def add(p, axis, grip, dwell=2, mark='', check='', tol=.0024):
    plan.append((p.copy(), axis, grip, dwell, mark, check, tol))

def build(s):
    tile = top(s,(364,414),(417,305))
    one = top(s,(203,518),(663,55))
    four = top(s,(279,512),(546,68))
    amb = top(s,(266.5,459.5),(593.5,75.5))
    gap = .5*(one+four)
    z0 = s['table'][2]
    high = max(amb[2]+.097,z0+.19)
    park = np.array([-.107,.221,amb[2]])
    # World azimuth of pad separation; either sign is equivalent.
    wc = s['cameras']['wrist']
    v = onplane(wc,(437,286),tile[2])-onplane(wc,(392,293),tile[2])
    srcaxis = math.atan2(v[1],v[0])+math.pi/2
    v = one-four
    dstaxis = math.atan2(v[1],v[0])+math.pi/2
    aa = math.pi/2
    az = amb[2]-.014
    tz = tile[2]-.014
    # The amber is grasped above the neighbors, and carried vertically clear.
    add(at(amb,high),aa,-1,2,'begin:open')
    add(at(amb,az),aa,-1)
    add(at(amb,az),aa,1,16,'','grasp')
    add(at(amb,high),aa,1)
    add(at(park,high),aa,1)
    add(at(park,az+.0004),aa,1)
    add(at(park,az+.0004),aa,-1,9,'','open')
    add(at(park,high),aa,-1,3,'end:open')
    add(at(tile,high),srcaxis,-1,2,'begin:pick')
    add(at(tile,tz+.038),srcaxis,-1)
    add(at(tile,tz),srcaxis,-1)
    add(at(tile,tz),srcaxis,1,16,'','grasp')
    add(at(tile,high),srcaxis,1,3,'end:pick','carry')
    add(at(gap,high),dstaxis,1,3,'begin:insert')
    add(at(gap,tz+.050),dstaxis,1)
    add(at(gap,tz+.010),dstaxis,1)
    add(at(gap,tz+.0003),dstaxis,1,4,'','',.0016)
    add(at(gap,tz+.0003),dstaxis,-1,6,'end:insert','open')
    add(at(gap,high),dstaxis,-1,22,'begin:withdraw')
    add(at(gap,high),dstaxis,-1,1,'end:withdraw')
    # Reacquire parked blocker, then retrace a vertical placement.
    add(at(park,high),aa,-1)
    add(at(park,az),aa,-1)
    add(at(park,az),aa,1,16,'','grasp')
    add(at(park,high),aa,1,3,'','carry')
    add(at(amb,high),aa,1)
    add(at(amb,az+.012),aa,1)
    add(at(amb,az+.0004),aa,1,4)
    add(at(amb,az+.0004),aa,-1,9,'','open')
    add(at(amb,high+.025),aa,-1,22)

def act(s, fixed, wrist):
    global idx, age, stable, failed, escape
    if not plan:
        build(s)
    tcp = np.array(s['tcp'])
    if failed:
        if escape is None:
            escape = at(tcp,max(tcp[2],s['table'][2]+.21))
        if np.linalg.norm(escape-tcp)<.005 or age>80:
            return {'done':True}
        age += 1
        return {'target':escape,'grip':-1}
    if idx>=len(plan):
        return {'done':True}
    p, axis, grip, dwell, mark, check, tol = plan[idx]
    sep = np.array(s['pads'][1])-np.array(s['pads'][0])
    cur = math.atan2(sep[1],sep[0])
    yaw = (axis-cur+math.pi/2)%math.pi-math.pi/2
    x,y,z,w = s['quat']
    localz = np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    tilt = np.cross(localz,np.array([0.,0.,-1.]))
    rot = .55*tilt
    rot[2] = .55*yaw
    rot *= min(1.,.075/max(1.e-9,np.linalg.norm(rot)))
    err = p-tcp
    cmd = {'delta':err*min(1.,.010/max(np.linalg.norm(err),1.e-9)),
           'rot':rot,'grip':grip}
    if age==0 and mark.startswith('begin:'):
        cmd['intent']=mark
    age += 1
    ready = (np.linalg.norm(err)<tol and abs(yaw)<.040
             and np.linalg.norm(tilt)<.045)
    if check=='open' and s['width']<.081:
        ready=False
    if ready:
        stable += 1
    else:
        stable = 0
    if stable>=dwell:
        if check in ('grasp','carry') and not (.010<s['width']<.060):
            failed=True
        if mark.startswith('end:'):
            cmd['intent']=mark
        idx += 1
        stable=0
        age=0
    elif age>85:
        failed=True
        age=0
    return cmd
