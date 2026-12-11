phase = "init"
age = 0
attempt = 0
src = None
dst = None
normal = None
floorz = 0.
grabz = 0.
placez = 0.
carryz = 0.
offset = None
axis0 = None
clearxy = None
clearticks = 0

def ray(cam, u, v):
    f = 384. / math.tan(math.radians(cam["fov_deg"] / 2.))
    d = np.array(cam["R"]) @ np.array([(383.5-u)/f, (383.5-v)/f, -1.])
    return np.array(cam["origin"]), d / np.linalg.norm(d)

def triang(cams, a, b):
    o, d = ray(cams["fixed"], a[0], a[1])
    p, e = ray(cams["wrist"], b[0], b[1])
    A = np.column_stack((d, -e))
    t = np.linalg.pinv(A) @ (p-o)
    return (o + t[0]*d + p + t[1]*e) * .5

def go(p):
    global phase, age
    phase = p
    age = 0

def orient(s, n):
    # Vertical tool, with pad 0 -> pad 1 pointing along n.
    a = np.array(s["pads"][1])-np.array(s["pads"][0])
    yaw = math.atan2(a[0]*n[1]-a[1]*n[0], a[0]*n[0]+a[1]*n[1])
    x,y,z,w = s["quat"]
    toolz = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
    corr = np.array([-toolz[1],toolz[0],yaw])
    return corr * min(.65, .071/max(.00001,np.linalg.norm(corr)))

def xyz(xy,z):
    return np.array([xy[0],xy[1],z])

def act(s, fixed, wrist):
    global age, attempt, src, dst, normal, floorz, grabz, placez, carryz
    global offset, axis0, clearxy, clearticks
    tcp = np.array(s["tcp"])
    if phase == "init":
        cams = s["cameras"]
        src = triang(cams,(409.7,400.2),(339.7,339.0))
        five = triang(cams,(201.4,489.6),(554.6,126.0))
        four = triang(cams,(276.7,485.7),(673.7,117.3))
        dst = (five+four)*.5
        row = five[:2]-four[:2]
        normal = np.array([row[1],-row[0]])/np.linalg.norm(row)
        axis0 = np.array([1.,0.])
        floorz = s["table"][2]
        h = np.clip(src[2]-floorz,.030,.046)
        grabz = floorz + h*.55
        carryz = floorz + .143
        offset = np.zeros(2)
        go("preattack")
        return {"intent":"begin:pick","grip":-1}

    age += 1
    pickside = phase in ("preattack","lower","close","test","retry")
    r = orient(s,axis0 if pickside else normal)
    cmd = {"rot":r, "grip":-1}
    at = src[:2]+offset
    if phase == "preattack":
        goal = xyz(at,carryz)
        if np.linalg.norm(tcp-goal)<.003 and np.linalg.norm(r)<.007 and s["width"]>.078:
            go("lower")
    elif phase == "lower":
        goal = xyz(at,grabz)
        if np.linalg.norm(tcp-goal)<.002 or (age>60 and np.linalg.norm(tcp-goal)<.004):
            grabz = tcp[2]
            go("close")
    elif phase == "close":
        goal = xyz(at,grabz)
        cmd["grip"] = 1
        if age >= 18:
            go("test")
    elif phase == "test":
        goal = xyz(at,carryz)
        cmd["grip"] = 1
        if tcp[2]>carryz-.004:
            # A grasp across the thin faces must maintain a nonempty jaw spacing.
            # Also check for the original green back edge still on the table.
            patch = fixed[130:134,132:142].astype(float)
            green = ((patch[:,:,1]>patch[:,:,0]*1.32) &
                     (patch[:,:,1]>patch[:,:,2]*1.12))
            if s["width"]<.013 or (green.sum()>=5 and s["width"]<.020):
                cmd["intent"] = "end:pick"
                go("retry")
            else:
                cmd["intent"] = "end:pick"
                go("transfer")
    elif phase == "retry":
        goal = xyz(at,carryz)
        if age>=15:
            attempt += 1
            if attempt>2:
                return {"done":True}
            offset = np.array([.002 if attempt==1 else -.002,0.])
            cmd["intent"] = "begin:pick"
            go("preattack")
    elif phase == "transfer":
        cmd["intent"] = "begin:insert"
        cmd["grip"] = 1
        goal = xyz(dst,carryz)
        placez = grabz+.0003
        go("align")
    elif phase == "align":
        goal = xyz(dst,carryz)
        cmd["grip"] = 1
        if np.linalg.norm(tcp-goal)<.002 and np.linalg.norm(r)<.004:
            go("seat")
    elif phase == "seat":
        # Slow final descent without lateral sweeping at row height.
        goal = xyz(dst,max(placez,tcp[2]-.004))
        cmd["grip"] = 1
        if tcp[2]<=placez+.0012 or (age>85 and tcp[2]<placez+.003):
            clearxy = tcp[:2].copy()
            placez = tcp[2]
            go("release")
    elif phase == "release":
        goal = xyz(clearxy,placez)
        if age>=5 and s["width"]>.080:
            cmd["intent"] = "end:insert"
            go("startwithdraw")
    elif phase == "startwithdraw":
        cmd["intent"] = "begin:withdraw"
        goal = xyz(clearxy,carryz+.025)
        go("withdraw")
    elif phase == "withdraw":
        goal = xyz(clearxy,carryz+.025)
        if np.linalg.norm(tcp-goal)<.004 and s["width"]>.080:
            clearticks += 1
        else:
            clearticks = 0
        if clearticks>=21:
            cmd["intent"] = "end:withdraw"
            go("finished")
    else:
        return {"done":True}

    if age>180 or s["step"]>970:
        return {"done":True,"intent":"stop: motion did not converge"}
    cmd["target"] = goal
    return cmd
