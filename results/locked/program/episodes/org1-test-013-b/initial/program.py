phase = "init"
age = 0
tries = 0
P = None
G = None
a0 = 0.
a1 = 0.
pickz = 0.
carryz = 0.
home = None
abortpos = None
last_width = 0.

def phase_to(p):
    global phase, age
    phase = p
    age = 0

def ray(cam, u, v):
    f = 128. / math.tan(math.radians(cam["fov_deg"])*.5)
    return np.array(cam["R"]) @ np.array([(127.5-u)/f, (127.5-v)/f, -1.])

def onplane(cam, uv, z):
    o = np.array(cam["origin"])
    d = ray(cam, uv[0], uv[1])
    return o + d*((z-o[2])/d[2])

def edge(im, uv, w, h):
    x,y = uv
    yy,xx = np.indices((256,256))
    a = im.astype(np.int16)
    sel = ((abs(xx-x)<w) & (abs(yy-y)<h) &
           (a[:,:,1]>a[:,:,0]+13) & (a[:,:,1]>a[:,:,2]+4))
    vs,us = sel.nonzero()
    if len(us)<4:
        return np.array(uv), None
    c = np.array([us.mean(),vs.mean()])
    dx = us-c[0]
    slope = float(np.sum(dx*(vs-c[1]))/max(1.,np.sum(dx*dx)))
    return c, slope

def pix(u,v):
    return (np.array([u,v])+.5)/3.-.5

def tile(s, fixed, wrist, fedge, wedge, wtop, slope0):
    cf,cw = s["cameras"]["fixed"],s["cameras"]["wrist"]
    pf,_ = edge(fixed, pix(*fedge), 5.5, 1.9)
    pw,k = edge(wrist, pix(*wedge), 8.1, 2.8)
    df,dw = ray(cf,*pf),ray(cw,*pw)
    of,ow = np.array(cf["origin"]),np.array(cw["origin"])
    ts = np.linalg.pinv(np.column_stack((df,-dw))) @ (ow-of)
    z = .5*((of+ts[0]*df)[2]+(ow+ts[1]*dw)[2])
    z = float(np.clip(z,s["table"][2]+.029,s["table"][2]+.050))
    uv = pw + (pix(*wtop)-pix(*wedge))
    center = onplane(cw,uv,z)
    slope = slope0 if k is None or abs(k-slope0)>.12 else k
    along = onplane(cw,uv+np.array([1.,slope]),z)-center
    ang = math.atan2(-along[0],along[1])
    return center,ang

def wrap(q):
    return math.atan2(math.sin(q),math.cos(q))

def rotation(s, angle):
    x,y,z,w = s["quat"]
    up = -np.array([2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)])
    pad = np.array(s["pads"][1])-np.array(s["pads"][0])
    e = wrap(angle-math.atan2(pad[1],pad[0]))
    r = .65*np.cross(up,np.array([0.,0.,1.]))
    r[2] = .65*e
    return r*min(1.,.075/max(.00001,np.linalg.norm(r))), abs(e)+np.linalg.norm(up[:2])

def at(v,z):
    return np.array([v[0],v[1],z])

def drive(s,goal,angle,grip,speed=.010):
    d = goal-np.array(s["tcp"])
    r,err = rotation(s,angle)
    return {"delta":d*min(1.,speed/max(.000001,np.linalg.norm(d))),
            "rot":r,"grip":grip}, np.linalg.norm(d), err

def act(s, fixed, wrist):
    global age,P,G,a0,a1,home,pickz,carryz,tries,last_width,abortpos
    tcp = np.array(s["tcp"])
    floor = s["table"][2]
    if phase == "init":
        P,a0 = tile(s,fixed,wrist,(366,416),(414,298),(415,284),.13)
        b,ab = tile(s,fixed,wrist,(502,512),(200,68),(199,55),-.04)
        c,ac = tile(s,fixed,wrist,(578,510),(81,73),(80,60),-.04)
        G = .5*(b+c)
        a1 = .5*(ab+ac)
        home = tcp.copy()
        pickz = floor+.60*(P[2]-floor)
        carryz = max(P[2],G[2])+.102
        phase_to("approach")
        return {"grip":-1,"intent":"begin:pick"}
    age += 1
    if age>170 and phase not in ("abort","done"):
        abortpos = tcp.copy()
        phase_to("abort")
    if phase=="approach":
        cmd,d,e = drive(s,at(P,carryz),a0,-1)
        if d<.003 and e<.05:
            phase_to("lower")
        return cmd
    if phase=="lower":
        cmd,d,e = drive(s,at(P,pickz),a0,-1,.004)
        if d<.0018 and e<.035:
            phase_to("close")
        return cmd
    if phase=="close":
        cmd,d,e = drive(s,at(P,pickz),a0,1,.002)
        if age>=22:
            if s["width"]<.012:
                tries += 1
                if tries<2:
                    pickz = max(floor+.017,pickz-.004)
                    phase_to("retry")
                else:
                    abortpos = tcp.copy()
                    phase_to("abort")
                cmd["intent"]="end:pick"
            else:
                last_width = s["width"]
                pickz = tcp[2]
                phase_to("lift")
        return cmd
    if phase=="retry":
        cmd,d,e = drive(s,at(P,carryz),a0,-1,.004)
        if d<.003 and s["width"]>.080:
            phase_to("approach")
            cmd["intent"]="begin:pick"
        return cmd
    if phase=="lift":
        cmd,d,e = drive(s,at(P,carryz),a0,1,.005)
        if age>6 and s["width"]<max(.011,last_width-.009):
            abortpos=tcp.copy()
            phase_to("abort")
            cmd["intent"]="end:pick"
        elif d<.003:
            phase_to("transfer")
            cmd["intent"]="end:pick"
        return cmd
    if phase=="transfer":
        cmd,d,e = drive(s,at(G,carryz),a1,1,.007)
        if age==1:
            cmd["intent"]="begin:insert"
        if s["width"]<.011:
            abortpos=tcp.copy()
            phase_to("abort")
            cmd["intent"]="end:insert"
        elif d<.002 and e<.035:
            phase_to("seat")
        return cmd
    if phase=="seat":
        # The bottom was on this same world-Z plane at acquisition.
        cmd,d,e = drive(s,at(G,pickz-.0005),a1,1,
                        .004 if tcp[2]>pickz+.035 else .0018)
        if d<.0014 or (age>55 and abs(tcp[2]-pickz)<.003):
            phase_to("release")
        return cmd
    if phase=="release":
        cmd = {"grip":-1}
        if age==1:
            cmd["intent"]="end:insert"
        if s["width"]>=.083 or (age>=20 and s["width"]>.079):
            abortpos=tcp.copy()
            phase_to("withdraw")
        return cmd
    if phase=="withdraw":
        cmd,d,e = drive(s,at(abortpos,floor+.225),a1,-1,.008)
        if age==1:
            cmd["intent"]="begin:withdraw"
        if d<.004:
            phase_to("clear")
        return cmd
    if phase=="clear":
        cmd={"grip":-1}
        if age>=21:
            cmd["intent"]="end:withdraw"
            phase_to("done")
        return cmd
    if phase=="abort":
        if age<18:
            return {"grip":-1}
        goal = at(abortpos,max(abortpos[2],floor+.22))
        if np.linalg.norm(goal-tcp)<.005 or age>110:
            phase_to("done")
        return {"target":goal,"grip":-1}
    return {"done":True}
