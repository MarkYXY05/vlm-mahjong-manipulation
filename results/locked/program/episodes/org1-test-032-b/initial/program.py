phase = "init"
age = 0
src = None
dst = None
floorz = 0.
pickz = 0.
carryz = 0.
seatz = 0.
anchor = None
stable = 0
tries = 0

def change(p):
    global phase, age, stable
    phase = p
    age = 0
    stable = 0

def ray(cam, uv):
    f = 384.0 / math.tan(math.radians(cam["fov_deg"]) / 2)
    v = np.array(cam["R"]) @ np.array([(383.5-uv[0])/f,
                                        (383.5-uv[1])/f, -1.])
    return np.array(cam["origin"]), v/np.linalg.norm(v)

def stereo(s, a, b):
    o,d = ray(s["cameras"]["fixed"], a)
    p,e = ray(s["cameras"]["wrist"], b)
    A = np.column_stack((d,-e))
    t = np.linalg.pinv(A) @ (p-o)
    return (o+t[0]*d+p+t[1]*e)*0.5

def stripe_uv(im, top, dy, half):
    # The dark green back strip is on the top plane. Use it for
    # sub-window registration, keeping the supplied top-center offset.
    u,v = top
    x = int((u-1)/3+.5)
    y = int((v+dy-1)/3+.5)
    patch = im[y-2:y+3,x-half:x+half+1].astype(float)
    r,g,b = patch[:,:,0],patch[:,:,1],patch[:,:,2]
    yy,xx = np.nonzero((g>r+8)&(g>b+4)&(g<145))
    if len(xx)>=4:
        du = (x-half+np.mean(xx))*3+1-u
        dv = (y-2+np.mean(yy))*3+1-(v+dy)
        return (u+np.clip(du,-2.,2.),v+np.clip(dv,-2.,2.))
    return top

def command(s, xy, z, grip, dzlim=.012):
    tcp = np.array(s["tcp"])
    goal = np.array([xy[0],xy[1],z])
    dx = goal-tcp
    dx[2] = np.clip(dx[2],-dzlim,dzlim)
    dx *= min(1., .0115/max(1.e-8,np.linalg.norm(dx)))
    # Level the hand and turn the closing axis parallel to world X.
    x,y,qz,w = s["quat"]
    handz = np.array([2*(x*qz+w*y),2*(y*qz-w*x),1-2*(x*x+y*y)])
    a = np.array(s["pads"][1])-np.array(s["pads"][0])
    err = -math.atan2(a[1],a[0])
    if err < -math.pi/2: err += math.pi
    if err > math.pi/2: err -= math.pi
    rot = np.cross(handz,np.array([0.,0.,-1.]))
    rot[2] = err
    rot *= min(.72,.074/max(1.e-7,np.linalg.norm(rot)))
    return dict(delta=dx,rot=rot,grip=grip)

def near(t,xy,z,tol=.004):
    return np.linalg.norm(t[:2]-xy[:2]) < tol and abs(t[2]-z)<tol

def act(s, fixed, wrist):
    global phase, age, stable, tries, src, dst, floorz, pickz, seatz, carryz, anchor
    t = np.array(s["tcp"])
    age += 1
    if phase=="init":
        F=[(386.,424.),(467.,490.),(563.,484.)]
        W=[(381.,277.),(251.,117.),(99.,130.)]
        pts=[stereo(s,stripe_uv(fixed,F[i],-5.5,5),
                      stripe_uv(wrist,W[i],13.,8)) for i in range(3)]
        src=pts[0]
        dst=(pts[1]+pts[2])/2
        floorz=s["table"][2]
        if not (.029<src[2]-floorz<.049 and abs(pts[2][1]-pts[1][1])>.069):
            return dict(done=True)
        pickz=src[2]-.015
        carryz=floorz+.151
        change("above")
        return dict(intent="begin:pick",grip=-1)
    if phase=="above":
        c=command(s,src,carryz,-1)
        a=np.array(s["pads"][1])-np.array(s["pads"][0])
        if near(t,src,carryz) and abs(a[1])<.003 and s["width"]>.078:
            change("down")
        elif age>125: change("abortpick")
        return c
    if phase=="down":
        c=command(s,src,pickz,-1,.0045)
        if near(t,src,pickz,.002): change("close")
        elif age>95: change("abortpick")
        return c
    if phase=="close":
        c=command(s,src,pickz,1)
        if age>=20:
            if .014<s["width"]<.045:
                seatz=t[2]-.0006
                change("lift")
            elif tries<1:
                tries+=1
                change("above")
            else: change("abortpick")
        return c
    if phase=="lift":
        c=command(s,src,carryz,1,.005)
        if s["width"]<.013 or age>115:
            change("abortpick")
        elif near(t,src,carryz):
            c["intent"]="end:pick"
            change("lateral")
        return c
    if phase=="lateral":
        xy=np.array([src[0],dst[1]])
        c=command(s,xy,carryz,1)
        if age==1: c["intent"]="begin:insert"
        if near(t,xy,carryz): change("align")
        elif age>120 or s["width"]<.013: change("abortinsert")
        return c
    if phase=="align":
        c=command(s,dst,carryz,1)
        if near(t,dst,carryz,.0025): change("lower")
        elif age>120 or s["width"]<.013: change("abortinsert")
        return c
    if phase=="lower":
        c=command(s,dst,seatz,1,.002 if t[2]<seatz+.019 else .005)
        if near(t,dst,seatz,.0018):
            stable+=1
        else:
            stable=0
        if stable>=3 or (age>75 and near(t,dst,seatz,.0035)):
            anchor=t.copy()
            change("release")
        elif age>120 or s["width"]<.013: change("abortinsert")
        return c
    if phase=="release":
        c=dict(target=anchor,grip=-1)
        if s["width"]>=.083 or age>35:
            c["intent"]="end:insert"
            change("withdraw")
        return c
    if phase=="withdraw":
        c=dict(target=[anchor[0],anchor[1],carryz+.028],grip=-1)
        if age==1: c["intent"]="begin:withdraw"
        if near(t,anchor,carryz+.028,.006):
            stable+=1
        else:
            stable=0
        if stable>=21 or age>120:
            c["intent"]="end:withdraw"
            change("finished")
        return c
    if phase=="abortpick" or phase=="abortinsert":
        # Avoid opening on a possibly suspended tile on a timeout.
        c=dict(intent="end:pick" if phase=="abortpick" else "end:insert")
        change("finished")
        return c
    return dict(done=True)
