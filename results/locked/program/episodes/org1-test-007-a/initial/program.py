phase = "init"
age = 0

def ray(s, cam, uv):
    k = s["cameras"][cam]
    f = 384.0 / math.tan(math.radians(k["fov_deg"])*0.5)
    u,v = uv
    d = np.array(k["R"]) @ np.array([(383.5-u)/f,(383.5-v)/f,-1.])
    return np.array(k["origin"]), d

def triang(s, a, b):
    o,d = ray(s,"fixed",a)
    p,e = ray(s,"wrist",b)
    ab = np.linalg.pinv(np.column_stack((d,-e))) @ (p-o)
    return (o+ab[0]*d+p+ab[1]*e)*0.5

def plane(s,cam,uv,z):
    o,d = ray(s,cam,uv)
    return o+d*((z-o[2])/d[2])

def normal(s, left, right, z):
    t = plane(s,"wrist",right,z)-plane(s,"wrist",left,z)
    a = np.array([t[1],-t[0]])
    if a[0]<0:
        a=-a
    return a/np.linalg.norm(a)

def top_pixel(im, uv):
    # Refine inside the known wrist top face, rejecting wood and dark sides.
    u,v = uv
    x=int(u/3)
    y=int(v/3)
    patch=im[y-7:y+8,x-10:x+11].astype(float)
    yy,xx=np.where((patch[:,:,2]>174) &
                   (patch[:,:,0]-patch[:,:,2]<44) &
                   (patch[:,:,1]>192))
    if len(xx)>=18 and len(xx)<140:
        return (3*(x-10+np.mean(xx))+1,3*(y-7+np.mean(yy))+1)
    return uv

def turn(s, n):
    p=np.array(s["pads"])
    t=p[1]-p[0]
    yaw=math.atan2(t[0]*n[1]-t[1]*n[0],t[0]*n[0]+t[1]*n[1])
    x,y,z,w=s["quat"]
    axis=np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    err=np.cross(axis,np.array([0.,0.,-1.]))
    err[2]=yaw
    r=.70*err
    return r*min(1.,.068/max(.00001,np.linalg.norm(r))),np.linalg.norm(err)

def at(xy,z):
    return np.array([xy[0],xy[1],z])

def go(name):
    global phase,age
    phase=name
    age=0

def act(s, fixed, wrist):
    global age,src,gap,ns,ng,zpick,zseat,high,side,held
    tcp=np.array(s["tcp"])
    table=s["table"][2]
    tag=""
    if phase=="init":
        F=[(362,405),(200,501),(299,492)]
        W=[top_pixel(wrist,p) for p in [(421,324),(672,94),(517,110)]]
        pts=[triang(s,a,b) for a,b in zip(F,W)]
        z=float(np.clip(np.median([p[2] for p in pts]),table+.029,table+.055))
        src,one,five=[plane(s,"wrist",b,z) for b in W]
        gap=(one+five)*.5
        ns=normal(s,(399,309),(445,314),z)
        ng=normal(s,(649,82),(695,77),z)
        # Use the actual orange patch for the obstacle's lateral coordinate.
        patch=fixed[140:168,85:100].astype(float)
        yy,xx=np.where((patch[:,:,0]>1.55*patch[:,:,1]) &
                       (patch[:,:,0]>65) & (patch[:,:,2]<65))
        bu=277 if len(xx)<2 else 3*(85+float(np.median(xx)))+1
        amber=plane(s,"fixed",(bu,441),table+.077)
        side=max(gap[1]+.045,amber[1]+.072)
        zpick=z-.013
        zseat=zpick-.0006
        high=zpick+.123
        held=False
        go("approach")
        tag="begin:pick"
    age+=1
    n=ns if phase in ("approach","lower","close","raise","cross") else ng
    r,angle=turn(s,n)
    grip=1 if held else -1
    speed=.009
    target=tcp.copy()
    if phase=="approach":
        target=at(src,high)
        if np.linalg.norm(target-tcp)<.004 and angle<.035 and s["width"]>.073:
            go("lower")
    elif phase=="lower":
        target=at(src,zpick)
        speed=.005
        if np.linalg.norm(target-tcp)<.0018 and angle<.04:
            go("close")
    elif phase=="close":
        grip=1
        target=at(src,zpick)
        if age>=20:
            if s["width"]<.010:
                tag="end:pick"
                go("abandon")
            else:
                held=True
                go("raise")
    elif phase=="raise":
        target=at(src,high)
        speed=.0055
        if s["width"]<.010:
            held=False
            tag="end:pick"
            go("abandon")
        elif np.linalg.norm(target-tcp)<.003:
            tag="end:pick"
            go("cross")
    elif phase=="cross":
        if age==1:
            tag="begin:insert"
        target=np.array([src[0],side,high])
        if np.linalg.norm(target-tcp)<.004:
            go("around")
    elif phase=="around":
        target=np.array([gap[0]+.023,side,high])
        if np.linalg.norm(target-tcp)<.004 and angle<.04:
            go("align")
    elif phase=="align":
        target=at(gap,high)
        if np.linalg.norm(target-tcp)<.002 and angle<.03:
            go("seat")
    elif phase=="seat":
        target=at(gap,zseat)
        speed=.004 if tcp[2]>zseat+.022 else .0018
        if np.linalg.norm(target-tcp)<.0014 or (age>60 and np.linalg.norm(target-tcp)<.003):
            go("release")
    elif phase=="release":
        held=False
        grip=-1
        target=at(gap,zseat)
        if s["width"]>=.082 and age>=5:
            tag="end:insert"
            go("up")
    elif phase=="up":
        if age==1:
            tag="begin:withdraw"
        target=at(gap,high+.04)
        speed=.007
        if np.linalg.norm(target-tcp)<.003:
            go("clear")
    elif phase=="clear":
        target=at(gap,high+.04)
        if age>=21:
            tag="end:withdraw"
            go("finished")
    elif phase=="abandon":
        if age==1:
            tag="begin:withdraw"
        grip=-1
        target=at(src,high)
        if age>40 and tcp[2]>high-.006:
            tag="end:withdraw"
            go("finished")
    else:
        return {"done":True}
    if age>165 or s["step"]>=975:
        return {"done":True,"intent":"stop: motion or clearance not confirmed"}
    d=target-tcp
    cmd={"delta":d*min(1.,speed/max(.00001,np.linalg.norm(d))),
         "rot":r,"grip":grip}
    if tag:
        cmd["intent"]=tag
    return cmd
