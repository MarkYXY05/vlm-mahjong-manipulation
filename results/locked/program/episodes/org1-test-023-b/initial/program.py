import numpy as np
import math

phase = "init"
age = 0
job = 0
tries = 0
pts = []
src = None
dst = None
anchor = None
grasp = None
safez = 0.
saved = None
abort_after = False

def ray(cam, u, v):
    f = 384. / math.tan(math.radians(cam["fov_deg"])*.5)
    d = np.array(cam["R"]) @ np.array([(383.5-u)/f, (383.5-v)/f, -1.])
    return np.array(cam["origin"]), d / np.linalg.norm(d)

def stereo(s, a, b):
    o,d = ray(s["cameras"]["fixed"], *a)
    p,e = ray(s["cameras"]["wrist"], *b)
    ts = np.linalg.pinv(np.column_stack((d,-e))) @ (p-o)
    return (o+ts[0]*d+p+ts[1]*e)*.5

def change(p):
    global phase, age
    phase = p
    age = 0

def atz(p,z):
    return np.array([p[0],p[1],z])

def configure(s):
    global src,dst,grasp,safez,tries
    tile,two,five,post,park = pts
    floor = s["table"][2]
    if job == 1:
        src = tile.copy()
        dst = (two+five)*.5
        grasp = atz(src,src[2]-.012)
    else:
        src = (post if job == 0 else park).copy()
        dst = (park if job == 0 else post).copy()
        grasp = atz(src,src[2]-.019)
    safez = max(floor+.145,grasp[2]+.075)
    tries = 0
    change("above")

def orient(s, wantx):
    # Level the flange Z axis downward and align the measured jaw axis.
    x,y,z,w = s["quat"]
    axis = np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    r = np.cross(axis,np.array([0.,0.,-1.]))
    h = np.array(s["pads"][1])-np.array(s["pads"][0])
    ang = math.atan2(h[1],h[0])
    goal = 0. if wantx else math.pi/2
    err = math.atan2(math.sin(goal-ang),math.cos(goal-ang))
    r[2] = err
    return r*.65

def act(s, fixed, wrist):
    global job, age, pts, saved, anchor, tries, abort_after
    t = np.array(s["tcp"])
    floor = s["table"][2]
    if phase == "init":
        tile = stereo(s,(408,414),(342,303))
        two = stereo(s,(490,519),(219,52))
        five = stereo(s,(566,518),(101,55))
        post = stereo(s,(502,460),(174,74))
        park = post + np.array([-.126,-.075,0.])
        pts = [tile,two,five,post,park]
        if not all(.023 < q[2]-floor < .12 for q in pts):
            return {"done":True}
        configure(s)
    age += 1
    rot = orient(s,job==1)
    def cmd(p,g,tag=None):
        d = {"target":p.tolist(),"rot":rot.tolist(),"grip":g}
        if tag is not None:
            d["intent"] = tag
        return d
    def near(p,eps=.002):
        return np.linalg.norm(t-p)<eps
    if phase == "finish":
        return {"done":True}
    if phase == "escape":
        p = atz(saved,safez)
        if near(p,.005) or age>75:
            if abort_after and job==1:
                job=2
                configure(s)
            else:
                change("finish")
        return cmd(p,-1)
    if phase == "above":
        p = atz(grasp,safez)
        if near(p,.003) and np.linalg.norm(rot)<.012 and s["width"]>.077:
            change("down")
            return cmd(p,-1,"begin:pick" if job==1 else None)
        if age>115:
            saved=t.copy()
            abort_after=True
            change("escape")
        return cmd(p,-1)
    if phase == "down":
        if near(grasp,.0018) or (age>45 and near(grasp,.004)):
            change("close")
        elif age>75:
            abort_after=True
            saved=t.copy()
            change("escape")
            return cmd(t,-1,"end:pick" if job==1 else None)
        return cmd(grasp,-1)
    if phase == "close":
        if age>=18:
            if s["width"]<.012:
                tries+=1
                if tries<3:
                    grasp[2]-=.002
                    change("above")
                else:
                    abort_after=True
                    saved=t.copy()
                    change("escape")
                return cmd(t,-1,"end:pick" if job==1 else None)
            anchor=t.copy()
            change("lift")
        return cmd(grasp,1)
    if phase == "lift":
        p=atz(anchor,safez)
        if near(p,.003):
            if s["width"]<.011:
                saved=t.copy()
                abort_after=True
                change("escape")
            else:
                change("carry")
            return cmd(p,1,"end:pick" if job==1 else None)
        return cmd(p,1)
    # Match the pickup pad height at set-down; carry the measured
    # horizontal grasp offset rather than assuming perfect centering.
    put = anchor.copy() if anchor is not None else t.copy()
    put[:2] += dst[:2]-src[:2]
    put[2] -= .0003
    if phase == "carry":
        p=atz(put,safez)
        if near(p,.002):
            change("seat")
            return cmd(p,1,"begin:insert" if job==1 else None)
        return cmd(p,1)
    if phase == "seat":
        p=put.copy()
        p[2]=max(put[2],t[2]-.0035)
        if near(put,.0012) or (age>65 and near(put,.0035)):
            saved=t.copy()
            change("release")
            return cmd(saved,-1,"end:insert" if job==1 else None)
        if age>100:
            # Do not force a jammed insertion. Carry it back to its source.
            if job==1:
                abort_after=True
                change("backhigh")
                return cmd(atz(t,safez),1,"end:insert")
        return cmd(p,1)
    if phase == "backhigh":
        if t[2]>safez-.003:
            change("backacross")
        return cmd(atz(t,safez),1)
    if phase == "backacross":
        p=atz(anchor,safez)
        if near(p,.003):
            change("backdown")
        return cmd(p,1)
    if phase == "backdown":
        if near(anchor,.002) or age>60:
            saved=t.copy()
            change("release")
        return cmd(anchor,1)
    if phase == "release":
        tag="begin:withdraw" if job==1 and age==1 else None
        if s["width"]>.083 or (age>16 and s["width"]>.079):
            change("up")
        return cmd(saved,-1,tag)
    if phase == "up":
        p=atz(saved,safez)
        if near(p,.003):
            change("clear")
        return cmd(p,-1)
    if phase == "clear":
        p=atz(saved,safez)
        if age >= (22 if job==1 else 4):
            tag="end:withdraw" if job==1 else None
            if job==2:
                change("finish")
            else:
                job+=1
                configure(s)
            return cmd(p,-1,tag)
        return cmd(p,-1)
    return {"done":True}
