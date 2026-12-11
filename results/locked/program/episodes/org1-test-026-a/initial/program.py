import numpy as np
import math

phase = "init"
age = 0
tries = 0
A = np.array

def unit(a):
    return a / max(1e-10, np.linalg.norm(a))

def ray(cam, uv):
    f = 128.0 / math.tan(math.radians(cam["fov_deg"])*0.5)
    u, v = uv
    d = A(cam["R"]) @ A([(127.5-u)/f, (127.5-v)/f, -1.])
    return A(cam["origin"]), unit(d)

def plane(cam, uv, z):
    o,d = ray(cam, uv)
    return o + d*((z-o[2])/d[2])

def tri(a,b,u,v):
    o,d = ray(a,u)
    p,e = ray(b,v)
    de = np.column_stack((d,-e))
    t = np.linalg.pinv(de) @ (p-o)
    return (o+d*t[0]+p+e*t[1])*0.5

def small(u,v):
    return (A([u,v])+0.5)/3.-0.5

def green(img):
    m = img.astype(float)
    r,g,b = m[:,:,0],m[:,:,1],m[:,:,2]
    return (g>r*1.32+4) & (g>b*1.12+3) & (r<100)

def patch(mask, uv, rx, ry):
    yy,xx = np.nonzero(mask)
    ok = (np.abs(xx-uv[0])<=rx) & (np.abs(yy-uv[1])<=ry)
    return np.column_stack((xx[ok],yy[ok]))

def locate(cf,cw,mf,mw,fc,wc,fe,we,z0,slope):
    u,v = small(*fc),small(*wc)
    guess = tri(cf,cw,u,v)
    a = patch(mf,small(*fe),5.8,1.7)
    b = patch(mw,small(*we),8.0,2.4)
    z = guess[2]
    if len(a)>=4 and len(b)>=6:
        h = tri(cf,cw,a.mean(axis=0),b.mean(axis=0))[2]
        if abs(h-z)<.005:
            z = (z+h)*.5
    z = float(np.clip(z,z0+.026,z0+.052))
    pt = (plane(cf,u,z)+plane(cw,v,z))*.5
    # In wrist pixels the long edge is approximately horizontal.
    k = slope
    if len(b)>=6:
        dx = b[:,0]-b[:,0].mean()
        fit = np.dot(dx,b[:,1]-b[:,1].mean())/max(1.,np.dot(dx,dx))
        if abs(fit-slope)<.16:
            k = .75*fit+.25*slope
    line = plane(cw,v+A([8.,8.*k]),z)-plane(cw,v,z)
    normal = unit(A([line[1],-line[0],0.]))
    if normal[0]<0:
        normal = -normal
    return pt,normal

def goto(name):
    global phase,age
    phase,age = name,0

def point(xy,z):
    return A([xy[0],xy[1],z])

def drive(p,q,goal,n,g,speed):
    # Level the hand and align the measured pad axis (modulo pi).
    x,y,z,w = q
    down = A([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    level = np.cross(down,A([0.,0.,-1.]))
    d = padvec
    yaw = math.atan2(d[0]*n[1]-d[1]*n[0], d[0]*n[0]+d[1]*n[1])
    if yaw>math.pi/2:
        yaw -= math.pi
    if yaw< -math.pi/2:
        yaw += math.pi
    rot = .65*level + A([0.,0.,.65*yaw])
    rot *= min(1.,.067/max(1e-9,np.linalg.norm(rot)))
    dist = np.linalg.norm(goal-p)
    step = (goal-p)*min(1.,speed/max(1e-9,dist))
    return dict(target=(p+step).tolist(),rot=rot.tolist(),grip=g),dist,abs(yaw)

def act(s,fixed,wrist):
    global age,tries,padvec,loose,goal,n0,n1,tablez,pickz,highz,seatz
    global seated_xy,atgrasp,edge0,edge_off,retxy
    p = A(s["tcp"])
    q = A(s["quat"])
    padvec = unit(A(s["pads"][1])-A(s["pads"][0]))
    cf,cw = s["cameras"]["fixed"],s["cameras"]["wrist"]
    age += 1
    if phase=="init":
        tablez = s["table"][2]
        mf,mw = green(fixed),green(wrist)
        loose,n0 = locate(cf,cw,mf,mw,(363,412),(419,309),
                          (364,407),(417,322),tablez,.117)
        five,na = locate(cf,cw,mf,mw,(183,506),(699,81),
                         (183,500),(699,93),tablez,-.08)
        two,nb = locate(cf,cw,mf,mw,(283,503),(541,90),
                        (283,496),(542,103),tablez,-.085)
        n1 = unit(na+nb)
        goal = (five+two)*.5
        edge0 = small(364,407)
        a = patch(mf,edge0,6,2)
        if len(a)>=4:
            edge0 = a.mean(axis=0)
        edge_off = loose-plane(cf,edge0,loose[2])
        pickz = tablez+.62*(loose[2]-tablez)
        highz = max(loose[2],goal[2])+.095
        goto("above")
        return dict(grip=-1,intent="begin:pick")
    if phase=="above":
        c,d,y = drive(p,q,point(loose,highz),n0,-1,.010)
        if d<.0025 and y<.04 and s["width"]>.078:
            goto("lower")
        return c
    if phase=="lower":
        c,d,y = drive(p,q,point(loose,pickz),n0,-1,.0038)
        if d<.0016:
            atgrasp = p.copy()
            goto("close")
        return c
    if phase=="close":
        c,d,y = drive(p,q,atgrasp,n0,1,.002)
        if age>=24:
            goto("lift")
        return c
    if phase=="lift":
        c,d,y = drive(p,q,point(atgrasp,highz),n0,1,.0038)
        if d<.003:
            c["intent"]="end:pick"
            if s["width"]<.010:
                goto("retry")
            else:
                # Maintain the measured pad-to-tile displacement.
                seated_xy = goal[:2]+atgrasp[:2]-loose[:2]
                seatz = atgrasp[2]+.0005
                goto("transfer_start")
        return c
    if phase=="retry":
        c,d,y = drive(p,q,point(loose,highz+.040),n0,-1,.005)
        if d<.003 and age>18:
            a = patch(green(fixed),edge0,13,7)
            if tries>=2 or len(a)<4:
                goto("stop")
            else:
                edge0 = a.mean(axis=0)
                loose = plane(cf,edge0,loose[2])+edge_off
                tries += 1
                goto("above")
                c["intent"]="begin:pick"
        return c
    if phase=="transfer_start":
        goto("transfer")
        return dict(grip=1,intent="begin:insert")
    if phase=="transfer":
        c,d,y = drive(p,q,point(seated_xy,highz),n1,1,.006)
        if d<.002 and y<.035:
            goto("insert")
        return c
    if phase=="insert":
        c,d,y = drive(p,q,point(seated_xy,seatz),n1,1,
                       .0038 if p[2]>seatz+.035 else .0017)
        if d<.0009 or (d<.003 and age>115):
            # No sideways correction after the release starts.
            retxy = p[:2].copy()
            goto("release")
            return dict(grip=-1,intent="end:insert")
        return c
    if phase=="release":
        if s["width"]>=.083 or age>=35:
            goto("withdraw")
            return dict(grip=-1,intent="begin:withdraw")
        return dict(grip=-1)
    if phase=="withdraw":
        dest = point(retxy,highz+.055)
        step = dest-p
        step *= min(1.,.006/max(1e-9,np.linalg.norm(step)))
        if np.linalg.norm(dest-p)<.003:
            goto("clear")
        return dict(target=(p+step).tolist(),grip=-1)
    if phase=="clear":
        if age>=21:
            goto("stop")
            return dict(grip=-1,intent="end:withdraw")
        return dict(target=point(retxy,highz+.055).tolist(),grip=-1)
    return dict(done=True)
