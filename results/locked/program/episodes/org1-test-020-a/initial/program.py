phase = "init"
ticks = 0
tries = 0
src = None
dest = None
floorz = 0.
pickz = 0.
high = 0.
safe_xy = None
jaw_yaw = 0.
mark = ""
w0 = 0.

def ray(cam, uv):
    # uv is in the original 768-square presentation
    f = 384. / math.tan(math.radians(cam["fov_deg"]) / 2.)
    d = np.array(cam["R"]) @ np.array([(383.5-uv[0])/f,
                                        (383.5-uv[1])/f, -1.])
    return np.array(cam["origin"]), d

def top_pixel(im, uv, wrist_view):
    # Localize the dark green lip where resolved. It is on opposite
    # projected edges of the pale top in the two views.
    u,v = uv
    i,j = int(u/3),int(v/3)
    a,b = max(0,i-8),max(0,j-7)
    p = im[b:j+8,a:i+9].astype(float)
    r,g,bl = p[:,:,0],p[:,:,1],p[:,:,2]
    y,x = np.nonzero((g>1.32*r+5) & (g>bl*1.05) & (r<125))
    if len(x)>=3:
        U = (a+np.median(x)+.5)*3-.5
        V = (b+np.median(y)+.5)*3-.5
        V += -13 if wrist_view else 6
        if abs(U-u)<6 and abs(V-v)<6:
            return [(U+u)*.5,(V+v)*.5]
    return uv

def triang(s, fixed, wrist, fuv, wuv):
    a,d = ray(s["cameras"]["fixed"],top_pixel(fixed,fuv,False))
    b,e = ray(s["cameras"]["wrist"],top_pixel(wrist,wuv,True))
    M = np.column_stack((d,-e))
    t = np.linalg.pinv(M) @ (b-a)
    return .5*(a+t[0]*d+b+t[1]*e)

def upright(s):
    x,y,z,w = s["quat"]
    axis = np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    tilt = np.cross(axis,np.array([0.,0.,-1.]))
    d = np.array(s["pads"][1])-np.array(s["pads"][0])
    err = (jaw_yaw-math.atan2(d[1],d[0])+math.pi/2)%math.pi-math.pi/2
    rot = .55*tilt+np.array([0.,0.,.55*err])
    return rot * min(1.,.076/max(.00001,np.linalg.norm(rot)))

def go(p):
    global phase,ticks
    phase,ticks = p,0

def xyz(xy,z):
    return np.array([xy[0],xy[1],z])

def act(s, fixed, wrist):
    global ticks,tries,src,dest,floorz,pickz,high,jaw_yaw,w0,safe_xy
    tcp = np.array(s["tcp"])
    if phase=="init":
        src = triang(s,fixed,wrist,(386,420),(379,289))
        five = triang(s,fixed,wrist,(192,505),(685,82))
        two = triang(s,fixed,wrist,(291,500),(529,93))
        dest = .5*(five+two)
        floorz = s["table"][2]
        h = np.clip(src[2]-floorz,.028,.056)
        pickz = floorz+.55*h
        high = max(src[2],dest[2])+.106
        # Wrist image long top edges climb slightly to the right:
        # long world axis approx (+.07,+1); its normal is the jaw line.
        jaw_yaw = math.atan2(-.07,1.)
        w0 = s["width"]
        go("above")
        return {"intent":"begin:pick","grip":-1}
    ticks += 1
    rot = upright(s)
    cmd = {"rot":rot,"grip":-1}
    target = tcp.copy()
    if phase=="above":
        target = xyz(src,high)
        if np.linalg.norm(target-tcp)<.004 and np.linalg.norm(rot)<.012 and s["width"]>w0-.004:
            go("lower")
        elif ticks>140:
            safe_xy=tcp[:2].copy()
            go("abort")
            cmd["intent"]="end:pick"
    elif phase=="lower":
        target = xyz(src,pickz)
        if np.linalg.norm(target-tcp)<.0027:
            go("close")
        elif ticks>95:
            safe_xy=tcp[:2].copy()
            go("abort")
            cmd["intent"]="end:pick"
    elif phase=="close":
        target = xyz(src,pickz)
        cmd["grip"]=1
        if ticks>=22:
            go("lift")
    elif phase=="lift":
        cmd["grip"]=1
        target = xyz(src,high)
        if np.linalg.norm(target-tcp)<.003 or ticks>100:
            cmd["intent"]="end:pick"
            if .011<s["width"]<.046 and abs(tcp[2]-high)<.007:
                go("insert_start")
            else:
                tries+=1
                safe_xy=tcp[:2].copy()
                go("retry" if tries<2 and s["width"]<.011 else "abort")
    elif phase=="retry":
        target = xyz(src,high)
        if ticks>=20:
            cmd["intent"]="begin:pick"
            go("above")
    elif phase=="insert_start":
        cmd["grip"]=1
        target = xyz(src,high)
        cmd["intent"]="begin:insert"
        go("around")
    elif phase=="around" or phase=="align":
        cmd["grip"]=1
        # First change lanes on the loose-tile side of the blocker.
        target = xyz([src[0],dest[1]],high) if phase=="around" else xyz(dest,high)
        if s["width"]<.010 or ticks>140:
            safe_xy=tcp[:2].copy()
            go("abort")
            cmd["intent"]="end:insert"
        elif np.linalg.norm(target-tcp)<.0028:
            go("align" if phase=="around" else "seat")
    elif phase=="seat":
        cmd["grip"]=1
        # Same pad height as at pickup, with a small seating allowance.
        seat = pickz-.0007
        target = xyz(dest,max(seat,tcp[2]-.003))
        if (abs(tcp[2]-seat)<.0018 and
            np.linalg.norm(tcp[:2]-dest[:2])<.003):
            go("settle")
        elif ticks>145:
            safe_xy=tcp[:2].copy()
            go("abort")
            cmd["intent"]="end:insert"
    elif phase=="settle":
        cmd["grip"]=1
        target=xyz(dest,pickz-.0007)
        if ticks>=5:
            cmd["grip"]=-1
            cmd["intent"]="end:insert"
            go("release")
    elif phase=="release":
        target=xyz(dest,pickz-.0007)
        if ticks==1:
            cmd["intent"]="begin:withdraw"
        if (ticks>=8 and s["width"]>=w0-.0015) or ticks>=40:
            safe_xy=tcp[:2].copy()
            go("up")
    elif phase=="abort":
        cmd["intent"]="begin:withdraw"
        go("up")
    elif phase=="up":
        target=xyz(safe_xy,high+.025)
        if tcp[2]>=target[2]-.004 or ticks>125:
            go("clear")
    elif phase=="clear":
        target=xyz(safe_xy,high+.025)
        if ticks>=22:
            cmd["intent"]="end:withdraw"
            go("done")
    else:
        return {"done":True}
    cmd["target"]=target
    return cmd
