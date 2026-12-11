import numpy as np
import math

phase = "init"
age = 0
tries = 0
active = ""
src = None
dst = None
ns = None
nd = None
pickz = 0.
floorz = 0.
safept = None
holdpt = None

def enter(p):
    global phase, age
    phase = p
    age = 0

def ray(cam, u, v):
    f = 384. / math.tan(math.radians(cam["fov_deg"])*0.5)
    d = np.array(cam["R"]) @ np.array([(383.5-u)/f, (383.5-v)/f, -1.])
    return np.array(cam["origin"]), d / np.linalg.norm(d)

def stereo(s, a, b):
    o, d = ray(s["cameras"]["fixed"], *a)
    p, e = ray(s["cameras"]["wrist"], *b)
    M = np.column_stack((d, -e))
    t = np.linalg.pinv(M) @ (p-o)
    return (o+t[0]*d+p+t[1]*e)*0.5

def normal(s, uv, slope, z):
    cam = s["cameras"]["wrist"]
    pts = []
    for i in [-1, 1]:
        o, d = ray(cam, uv[0]+18*i, uv[1]+18*i*slope)
        pts.append(o+d*((z-o[2])/d[2]))
    l = pts[1]-pts[0]
    n = np.array([l[1], -l[0]])
    if n[0] < 0:
        n = -n
    return n/np.linalg.norm(n)

def pt(a,z):
    return np.array([a[0],a[1],z])

def align(s,n):
    pads = np.array(s["pads"])
    d = pads[1]-pads[0]
    yaw = math.atan2(d[0]*n[1]-d[1]*n[0], d[0]*n[0]+d[1]*n[1])
    x,y,z,w = s["quat"]
    axis = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
    r = np.cross(axis, np.array([0.,0.,-1.]))
    r[2] = yaw
    return r

def cmd(s, p, n, g):
    r = align(s,n)
    return {"target":p.tolist(), "rot":(r*min(0.72,0.075/max(1.e-7,np.linalg.norm(r)))).tolist(),
            "grip":g}

def begin(c, name):
    global active
    active = name
    c["intent"] = "begin:"+name
    return c

def end(c):
    global active
    if active:
        c["intent"] = "end:"+active
    active = ""
    return c

def nearby(t,p,tol):
    return np.linalg.norm(t-p) < tol

def act(s, fixed, wrist):
    global phase, age, tries, src, dst, ns, nd, pickz, floorz, safept, holdpt
    t = np.array(s["tcp"])
    age += 1
    if phase == "init":
        floorz = s["table"][2]
        src = stereo(s,(405,407),(349,322))
        a = stereo(s,(188,523),(688,46))
        b = stereo(s,(294,519),(524,53))
        dst = (a+b)*0.5
        ns = normal(s,(349,322),0.10,src[2])
        nd = normal(s,(524,53),-0.11,dst[2])
        if not (.024 < src[2]-floorz < .065 and np.linalg.norm(a[:2]-b[:2]) > .073):
            return {"done":True}
        pickz = floorz+0.55*(src[2]-floorz)
        enter("approach")
        return begin(cmd(s,pt(src,floorz+.15),ns,-1),"pick")

    if phase == "approach":
        p = pt(src,floorz+.15)
        if nearby(t,p,.004) and np.linalg.norm(align(s,ns)) < .04 and s["width"]>.078:
            enter("lower")
        elif age > 190:
            enter("stop")
            return end({"grip":-1})
        return cmd(s,p,ns,-1)

    if phase == "lower":
        p = pt(src,pickz)
        if nearby(t,p,.0018) and age > 10:
            enter("close")
        elif age > 110:
            safept = pt(t,floorz+.18)
            enter("escape")
            return end({"grip":-1})
        return cmd(s,p,ns,-1)

    if phase == "close":
        p = pt(src,pickz)
        if age >= 16:
            if .012 < s["width"] < .048:
                # Preserve actual grasp height for the set-down.
                pickz = t[2]
                enter("lift")
            else:
                enter("retryup")
                return end(cmd(s,p,ns,-1))
        return cmd(s,p,ns,1)

    if phase == "retryup":
        p = pt(src,floorz+.15)
        if nearby(t,p,.004) or age > 110:
            tries += 1
            if tries >= 2:
                enter("stop")
            else:
                pickz = floorz+.45*(src[2]-floorz)
                enter("approach")
                return begin(cmd(s,p,ns,-1),"pick")
        return cmd(s,p,ns,-1)

    if phase == "lift":
        p = pt(src,floorz+.145)
        if s["width"] < .011:
            enter("retryup")
            return end(cmd(s,p,ns,-1))
        if nearby(t,p,.003):
            enter("transfer")
            return end(cmd(s,p,ns,1))
        if age > 130:
            enter("putback")
        return cmd(s,p,ns,1)

    if phase == "putback":
        p = pt(src,pickz)
        if nearby(t,p,.002) or age > 100:
            safept = pt(t,floorz+.18)
            enter("escape")
            return end({"grip":-1})
        return cmd(s,p,ns,1)

    if phase == "transfer":
        p = pt(dst,floorz+.145)
        c = cmd(s,p,nd,1)
        if age == 1:
            return begin(c,"insert")
        if s["width"] < .011:
            safept = pt(t,floorz+.19)
            enter("escape")
            return end({"grip":-1})
        if nearby(t,p,.0025) and np.linalg.norm(align(s,nd)) < .025:
            enter("preseat")
        elif age > 180:
            enter("returnhigh")
            return end({"grip":1})
        return c

    if phase == "returnhigh":
        p = pt(src,floorz+.145)
        if nearby(t,p,.004):
            enter("putback")
        elif age > 130:
            enter("stop")
        return cmd(s,p,ns,1)

    if phase == "preseat":
        p = pt(dst,pickz+.012)
        if nearby(t,p,.002):
            enter("seat")
        elif age > 110:
            enter("returnhigh")
            return end(cmd(s,pt(dst,floorz+.145),nd,1))
        return cmd(s,p,nd,1)

    if phase == "seat":
        p = pt(dst,max(pickz-.0004,t[2]-.0014))
        if (age > 12 and t[2] <= pickz+.0010) or age > 65:
            holdpt = t.copy()
            safept = pt(holdpt,floorz+.21)
            enter("release")
            return end({"target":holdpt.tolist(),"grip":-1})
        return cmd(s,p,nd,1)

    if phase == "release":
        c = {"target":holdpt.tolist(),"grip":-1}
        if age == 1:
            return begin(c,"withdraw")
        if s["width"] >= .082 and age >= 8:
            enter("straightup")
        elif age > 55:
            enter("straightup")
        return c

    if phase == "straightup" or phase == "escape":
        c = {"target":safept.tolist(),"grip":-1}
        if nearby(t,safept,.005) or age > 140:
            enter("clearhold")
        return c

    if phase == "clearhold":
        c = {"target":safept.tolist(),"grip":-1}
        if age >= 22:
            enter("stop")
            return end(c)
        return c

    return {"done":True}
