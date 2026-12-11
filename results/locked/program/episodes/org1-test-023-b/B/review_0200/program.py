import numpy as np
import math

phase = "init"
age = 0
job = 0                       # park post, insert tile, restore post
tile = None
gap = None
home = np.array([.0009554, -.1152038, .964212])
park = home + np.array([-.126, -.075, 0.])
src = None
dest = None
hold = None
retry = 0
failed = False

def ray(cam, uv):
    f = 384. / math.tan(math.radians(cam["fov_deg"])*.5)
    u,v = uv
    d = np.array(cam["R"]) @ np.array([(383.5-u)/f,(383.5-v)/f,-1.])
    return np.array(cam["origin"]), d

def point(s, a, b):
    o,d = ray(s["cameras"]["fixed"],a)
    p,e = ray(s["cameras"]["wrist"],b)
    k = np.linalg.pinv(np.column_stack((d,-e))) @ (p-o)
    return (o+k[0]*d+p+k[1]*e)*.5

def go(name):
    global phase,age
    phase = name
    age = 0

def high(p):
    return np.array([p[0],p[1],1.045])

def rotation(s):
    x,y,z,w = s["quat"]
    axis = np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    r = np.cross(axis,np.array([0.,0.,-1.]))
    h = np.array(s["pads"][1])-np.array(s["pads"][0])
    err = (0. if job==1 else math.pi/2)-math.atan2(h[1],h[0])
    r[2] = math.atan2(math.sin(err), math.cos(err))
    return .65*r

def act(s, fixed, wrist):
    global tile,gap,src,dest,hold,job,age,retry,failed,park
    t = np.array(s["tcp"])
    if phase=="init":
        tile = point(s,(408,414),(728,603))
        two = point(s,(490,519),(346,214))
        five = point(s,(566,518),(536,209))
        gap = .5*(two+five)
        tile[2] -= .012
        gap[2] = tile[2]
        src,dest = home.copy(),park.copy()
        go("carry")
    age += 1
    rot = rotation(s)
    def cmd(p,g,tag=None):
        out = {"target":p.tolist(),"grip":g,"rot":rot.tolist()}
        if tag is not None:
            out["intent"] = tag
        return out
    def near(p,eps=.002):
        return np.linalg.norm(p-t)<eps

    if phase=="finish" or s["step"]>=998:
        return {"done":True}

    if phase=="above":
        p = high(src)
        if near(p,.003) and np.linalg.norm(rot)<.015 and s["width"]>.084:
            go("down")
            return cmd(p,-1,"begin:pick" if job==1 else None)
        if age>145:
            if job==1:
                failed=True
                job=2
                src,dest=park.copy(),home.copy()
                go("above")
            else:
                go("finish")
        return cmd(p,-1)

    if phase=="down":
        if near(src,.0015):
            go("close")
        elif age>75:
            hold=t.copy()
            failed=True
            go("rise")
            return cmd(t,-1,"end:pick" if job==1 else None)
        return cmd(src,-1)

    if phase=="close":
        if age>=15:
            if s["width"]<.012:
                retry+=1
                if retry<=1:
                    src[2]-=.002
                    go("above")
                else:
                    failed=True
                    hold=t.copy()
                    go("rise")
                return cmd(t,-1,"end:pick" if job==1 else None)
            hold=t.copy()
            dest += hold-src
            go("lift")
        return cmd(src,1)

    if phase=="lift":
        p=high(hold)
        if near(p,.003):
            if s["width"]<.011:
                failed=True
                hold=t.copy()
                go("rise")
            else:
                go("carry")
            return cmd(p,1,"end:pick" if job==1 else None)
        return cmd(p,1)

    if phase=="carry":
        p=high(dest)
        if near(p,.0018):
            go("seat")
            return cmd(p,1,"begin:insert" if job==1 else None)
        return cmd(p,1)

    if phase=="seat" or phase=="returnseat":
        # Full clearance during lateral travel; vertical descent only.
        p=dest.copy()
        if t[2]-dest[2]<.012:
            p[2]=max(dest[2],t[2]-.0035)
        if near(dest,.0011) or (age>58 and near(dest,.0028)):
            was_insert=(phase=="seat" and job==1)
            hold=t.copy()
            if job==0:
                park=hold.copy()
            go("release")
            return cmd(hold,-1,"end:insert" if was_insert else None)
        if phase=="seat" and job==1 and age>74:
            # Obstructed: lift vertically and set it back at pickup.
            failed=True
            hold=t.copy()
            go("undo_up")
            return cmd(high(hold),1,"end:insert")
        return cmd(p,1)

    if phase=="undo_up":
        if near(high(hold),.003):
            dest=src.copy()
            go("undo_across")
        return cmd(high(hold),1)
    if phase=="undo_across":
        if near(high(dest),.002):
            go("returnseat")
        return cmd(high(dest),1)

    if phase=="release":
        tag="begin:withdraw" if job==1 and not failed and age==1 else None
        if s["width"]>.085:
            go("rise")
        return cmd(hold,-1,tag)

    if phase=="rise":
        p=high(hold)
        if near(p,.0025):
            go("clear")
        return cmd(p,-1)

    if phase=="clear":
        p=high(hold)
        if age >= (22 if job==1 else 3):
            tag="end:withdraw" if job==1 and not failed else None
            if job==2:
                go("finish")
            else:
                job+=1
                retry=0
                if job==1:
                    src,dest=tile.copy(),gap.copy()
                else:
                    src,dest=park.copy(),home.copy()
                go("above")
            return cmd(p,-1,tag)
        return cmd(p,-1)
    return {"done":True}
