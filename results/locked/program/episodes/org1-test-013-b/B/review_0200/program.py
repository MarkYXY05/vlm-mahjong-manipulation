phase = "close"
age = 0
hist = []
source = None
goal = None
yaw0 = 0.
yaw1 = 0.
seat = 0.
high = 0.
held = 0.
liftxy = None
tries = 0

def change(p):
    global phase, age
    phase = p
    age = 0

def plane(cam,u,v,z):
    o = np.array(cam["origin"])
    f = 128./math.tan(math.radians(cam["fov_deg"])*.5)
    ray = np.array(cam["R"]) @ np.array([(127.5-u)/f,(127.5-v)/f,-1.])
    return o + ray*((z-o[2])/ray[2])

def boundary(s,img,px,py,z):
    # Locate the back (green) stripe; offset to the middle of the top.
    u = (px+.5)/3.-.5
    v = (py+.5)/3.-.5
    yy,xx = np.indices((256,256))
    a = img.astype(np.int16)
    m = ((abs(xx-u)<6.) & (abs(yy-v)<2.1) &
         (a[:,:,1]>a[:,:,0]+12) & (a[:,:,1]>a[:,:,2]+4))
    ys,xs = m.nonzero()
    k = -.04
    if len(xs)>=5:
        u = .5*(float(xs.max())+float(xs.min()))
        v = ys.mean()
        dx = xs-xs.mean()
        k = float(np.clip((dx*(ys-v)).sum()/max(1.,(dx*dx).sum()),-.16,.08))
    cam = s["cameras"]["fixed"]
    p = plane(cam,u,v+2.1,z)
    side = plane(cam,u+1.,v+2.1+k,z)-p
    # side points approximately toward -world Y. Choose +X normal.
    return p,math.atan2(side[0],-side[1])

def pose(xy,z):
    return np.array([xy[0],xy[1],z])

def drive(s,where,yaw,g,lim):
    p = np.array(s["tcp"])
    d = 1.5*(where-p)
    d *= min(1.,lim/max(1.e-8,np.linalg.norm(d)))
    pad = np.array(s["pads"][1])-np.array(s["pads"][0])
    e = yaw-math.atan2(pad[1],pad[0])
    e = math.atan2(math.sin(e),math.cos(e))
    x,y,z,w = s["quat"]
    up = -np.array([2*(x*z+y*w),2*(y*z-x*w),1.-2*(x*x+y*y)])
    r = .7*np.cross(up,np.array([0.,0.,1.]))
    r[2] = .7*e
    r *= min(1.,.065/max(1.e-8,np.linalg.norm(r)))
    return {"delta":d,"rot":r,"grip":g}

def act(s,fixed,wrist):
    global source,goal,yaw0,yaw1,seat,high,age,hist,held,liftxy,tries
    p = np.array(s["tcp"])
    w = s["width"]
    if source is None:
        source = p.copy()
        pad = np.array(s["pads"][1])-np.array(s["pads"][0])
        yaw0 = math.atan2(pad[1],pad[0])
        top = s["table"][2]+.040
        b,ab = boundary(s,fixed,502,512,top)
        c,ac = boundary(s,fixed,578,510,top)
        goal = .5*(b+c)
        yaw1 = .5*(ab+ac)
        seat = p[2]-.0006
        high = top+.090
    age += 1
    if phase=="close":
        cmd = drive(s,pose(source,seat),yaw0,1,.0025)
        hist.append(w)
        if len(hist)>10:
            hist.pop(0)
        if age>=24 and .012<w<.045 and max(hist)-min(hist)<.0009:
            held = w
            seat = p[2]
            source = p.copy()
            change("lift")
        elif age>=80 or (age>25 and w<.011):
            change("unclamp")
            cmd["intent"]="end:pick"
        return cmd
    if phase=="unclamp":
        cmd = {"grip":-1}
        if age>=18 and w>.084:
            if tries==0:
                tries += 1
                seat = max(s["table"][2]+.018,seat-.002)
                hist = []
                change("close")
                cmd["intent"]="begin:pick"
            else:
                liftxy = p.copy()
                change("retreat")
        return cmd
    if phase=="lift":
        cmd = drive(s,pose(source,high),yaw0,1,.009)
        if w<max(.011,held-.006) or age>140:
            liftxy = p.copy()
            change("failed")
            cmd["intent"]="end:pick"
        elif abs(p[2]-high)<.002:
            change("cross")
            cmd["intent"]="end:pick"
        return cmd
    if phase=="cross":
        cmd = drive(s,pose(goal,high),yaw1,1,.011)
        if age==1:
            cmd["intent"]="begin:insert"
        if w<max(.011,held-.006) or age>180:
            liftxy = p.copy()
            change("failed")
            cmd["intent"]="end:insert"
        elif np.linalg.norm(p-pose(goal,high))<.0018:
            change("down")
        return cmd
    if phase=="down":
        dest = pose(goal,seat-.0004)
        cmd = drive(s,dest,yaw1,1,.007 if p[2]>seat+.020 else .0028)
        if (np.linalg.norm(p-dest)<.0012 or
            (age>120 and abs(p[2]-seat)<.002)):
            change("open")
        elif age>155 or w<max(.011,held-.006):
            liftxy = p.copy()
            change("failed")
            cmd["intent"]="end:insert"
        return cmd
    if phase=="open":
        cmd = {"grip":-1}
        if age==1:
            cmd["intent"]="end:insert"
        if w>.0855 and age>=14:
            liftxy = p.copy()
            change("retreat")
        return cmd
    if phase=="failed":
        # Do not sweep sideways through a row or drop a held tile.
        if w>=max(.011,held-.006):
            return {"done":True}
        change("retreat")
        return {"grip":-1}
    if phase=="retreat":
        dest = pose(liftxy,s["table"][2]+.22)
        cmd = drive(s,dest,yaw1 if tries==0 else yaw0,-1,.010)
        # Keep the release orientation unchanged on withdrawal.
        cmd["rot"] = [0.,0.,0.]
        if age==1:
            cmd["intent"]="begin:withdraw"
        if abs(p[2]-dest[2])<.003 or age>180:
            change("clear")
        return cmd
    if phase=="clear":
        cmd = {"grip":-1}
        if age>=21:
            cmd["intent"]="end:withdraw"
            change("done")
        return cmd
    return {"done":True}
