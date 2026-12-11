import numpy as np
import math

phase = "init"
age = 0
tries = 0
home = None
goal = None
pickaxis = None
placeaxis = None
clearz = 0.
holdz = 0.
fullwidth = 0.
retreat = None

def unit(v):
    return v / max(np.linalg.norm(v), 1.e-9)

def ray(cam, uv):
    f = 128. / math.tan(math.radians(cam["fov_deg"])*0.5)
    return unit(np.array(cam["R"]) @ np.array([
        (127.5-uv[0])/f, (127.5-uv[1])/f, -1.]))

def plane(cam, uv, z):
    o = np.array(cam["origin"])
    v = ray(cam, uv)
    return o + v*((z-o[2])/v[2])

def uv256(p):
    return (np.array(p)+0.5)/3.-0.5

def corrected(img, center, stripe):
    # Localize the green back-edge stripe; use its displacement to
    # refine the annotated center without treating the stripe as center.
    a = uv256(center)
    b = uv256(stripe)
    yy, xx = np.indices((256,256))
    r = img[:,:,0].astype(float)
    g = img[:,:,1].astype(float)
    m = ((abs(xx-b[0]) < 6) & (abs(yy-b[1]) < 2.3)
         & (g > r+10) & (r < 125))
    y,x = np.nonzero(m)
    if len(x) >= 3:
        a = a + np.clip(np.array([x.mean(),y.mean()])-b,-0.85,0.85)
    return a

def stereo(c1,c2,u,v):
    o = np.array(c1["origin"])
    p = np.array(c2["origin"])
    a,b = ray(c1,u),ray(c2,v)
    t = np.linalg.pinv(np.column_stack((a,-b))) @ (p-o)
    return (o+a*t[0]+p+b*t[1])*0.5

def goto(n):
    global phase,age
    phase,age = n,0

def attitude(s,axis):
    x,y,z,w = s["quat"]
    down = np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    v = np.array(s["pads"][1])-np.array(s["pads"][0])
    yaw = math.atan2(v[0]*axis[1]-v[1]*axis[0],
                     v[0]*axis[0]+v[1]*axis[1])
    corr = np.cross(down,np.array([0.,0.,-1.]))
    corr[2] += yaw
    return corr

def at(p,z):
    return np.array([p[0],p[1],z])

def act(s,fixed,wrist):
    global home,goal,pickaxis,placeaxis,clearz,holdz,age,tries,fullwidth,retreat
    tcp = np.array(s["tcp"])
    tablez = s["table"][2]
    if phase == "init":
        cf,cw = s["cameras"]["fixed"],s["cameras"]["wrist"]
        fc = [(379.5,399.5),(216.8,497),(290,506.8)]
        fe = [(380,394.5),(219,491),(291.5,501)]
        wc = [(391.4,341),(646.5,101.5),(527.5,79.5)]
        we = [(390,353.5),(644,114),(526,92)]
        pts = []
        views = []
        for i in range(3):
            u = corrected(fixed,fc[i],fe[i])
            v = corrected(wrist,wc[i],we[i])
            pts.append(stereo(cf,cw,u,v))
            views.append((u,v))
        top = float(np.median([p[2] for p in pts]))
        if not tablez+.02 < top < tablez+.06:
            return {"done":True}
        pts = [(plane(cf,u,top)+plane(cw,v,top))*0.5 for u,v in views]
        home,b4,b2 = pts
        goal = (b4+b2)*0.5
        longv = plane(cw,uv256((414,344)),top)-plane(cw,uv256((369,338)),top)
        pickaxis = unit(np.array([longv[1],-longv[0],0.]))
        row = b4-b2
        placeaxis = unit(np.array([row[1],-row[0],0.]))
        clearz = top+.084
        holdz = tablez + .59*(top-tablez)
        fullwidth = s["width"]
        goto("approach")
        return {"grip":-1,"intent":"begin:pick"}

    age += 1
    if phase == "done":
        return {"done":True}
    if s["step"] > 965 and phase not in ("escape","wait","up"):
        retreat = tcp.copy()
        goto("escape")

    target = tcp.copy()
    axis = pickaxis
    grip = -1
    speed = .008
    event = ""
    if phase == "approach":
        target = at(home,clearz)
        if np.linalg.norm(target-tcp)<.003 and np.linalg.norm(attitude(s,axis))<.04:
            goto("lower")
    elif phase == "lower":
        target = at(home,holdz)
        speed = .0035
        if np.linalg.norm(target-tcp)<.0018:
            goto("close")
    elif phase == "close":
        target = at(home,holdz)
        grip = 1
        if age>=18:
            goto("lift")
    elif phase == "lift":
        grip = 1
        target = at(home,clearz)
        speed = .004
        if np.linalg.norm(target-tcp)<.003:
            event = "end:pick"
            if s["width"] < .010:
                tries += 1
                if tries < 2:
                    goto("retry")
                else:
                    retreat = tcp.copy()
                    goto("escape")
            else:
                goto("carry")
    elif phase == "retry":
        target = at(home,clearz)
        if age>=18:
            event = "begin:pick"
            goto("approach")
    elif phase == "carry":
        grip = 1
        axis = placeaxis
        target = at(goal,clearz)
        if age==1:
            event = "begin:insert"
        if np.linalg.norm(target-tcp)<.0025 and np.linalg.norm(attitude(s,axis))<.035:
            goto("seat")
    elif phase == "seat":
        axis = placeaxis
        grip = 1
        target = at(goal,holdz-.0005)
        speed = .003 if tcp[2]>holdz+.020 else .0014
        if np.linalg.norm(target-tcp)<.0016:
            goto("release")
    elif phase == "release":
        axis = placeaxis
        target = at(goal,holdz-.0005)
        if age>=8 and (s["width"]>=fullwidth-.0015 or age>=26):
            event = "end:insert"
            retreat = target.copy()
            goto("up")
    elif phase == "up" or phase == "escape":
        axis = placeaxis if phase=="up" else pickaxis
        if age==1:
            event = "begin:withdraw"
        target = at(retreat, max(clearz+.045,retreat[2]))
        speed = .005
        if np.linalg.norm(tcp-target)<.003:
            retreat = target.copy()
            goto("wait")
    elif phase == "wait":
        axis = placeaxis
        target = retreat
        if age>=22:
            event = "end:withdraw"
            goto("done")

    err = target-tcp
    rot = attitude(s,axis)
    cmd = {"target":tcp+err*min(1.,speed/max(np.linalg.norm(err),1.e-9)),
           "rot":rot*min(.7,.06/max(np.linalg.norm(rot),1.e-9)),
           "grip":grip}
    if event:
        cmd["intent"] = event
    return cmd
