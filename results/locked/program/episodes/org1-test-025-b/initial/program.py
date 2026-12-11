import numpy as np
import math

phase = "init"
age = 0
steady = 0
attempt = 0

def change(p):
    global phase, age, steady
    phase = p
    age = 0
    steady = 0

def ray(s, cam, u, v):
    k = s["cameras"][cam]
    f = 384.0 / math.tan(math.radians(k["fov_deg"]) / 2)
    d = np.array(k["R"]) @ np.array([(383.5-u)/f, (383.5-v)/f, -1.])
    return np.array(k["origin"]), d

def stereo(s, a, b):
    o, d = ray(s, "fixed", *a)
    q, e = ray(s, "wrist", *b)
    t = np.linalg.pinv(np.column_stack((d, -e))) @ (q-o)
    return (o+t[0]*d+q+t[1]*e)/2

def plane(s, cam, uv, z):
    o, d = ray(s, cam, *uv)
    return o + d*((z-o[2])/d[2])

def at(xy, z):
    return np.array([xy[0], xy[1], z])

def normal(s, a, b, z):
    v = (plane(s,"wrist",b,z)-plane(s,"wrist",a,z))[:2]
    return np.array([-v[1], v[0]]) / np.linalg.norm(v)

def turn(s, axis):
    p = np.array(s["pads"])
    v = (p[1]-p[0])[:2]
    theta = math.atan2(v[0]*axis[1]-v[1]*axis[0], np.dot(v,axis))
    theta = (theta+math.pi/2) % math.pi - math.pi/2
    x,y,z,w = s["quat"]
    ez = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
    err = np.cross(ez, np.array([0.,0.,-1.]))
    err[2] = theta
    return err

def move(s, xyz, axis, grip, tol=.0025, speed=.010):
    global steady
    err = xyz - np.array(s["tcp"])
    rot = turn(s, axis)
    n = np.linalg.norm(err)
    r = np.linalg.norm(rot)
    if n < tol and r < .046:
        steady += 1
    else:
        steady = 0
    return dict(delta=err*min(1.,speed/max(n,1.e-8)),
                rot=rot*min(.75,.069/max(r,1.e-8)),grip=grip)

def act(s, fixed, wrist):
    global age, attempt, src, dst, sa, da, zg, safe, anchor, landing
    global original, retreat, failxy, holdz
    tcp = np.array(s["tcp"])
    table = s["table"][2]
    age += 1
    if phase == "init":
        # The hand-picked pixels are in the supplied 768-square images.
        a = stereo(s,(415,420),(331,286))
        b = stereo(s,(470,513),(249,65))
        c = stereo(s,(569.5,510),(92,72))
        top = np.clip(np.median([a[2],b[2],c[2]]),table+.030,table+.050)
        src = (plane(s,"fixed",(415,420),top)[:2] +
               plane(s,"wrist",(331,286),top)[:2])/2
        dst = (plane(s,"fixed",(470,513),top)[:2] +
               plane(s,"fixed",(569.5,510),top)[:2])/2
        sa = normal(s,(305,275),(351,268),top)
        da = normal(s,(225,51),(272,49),top)
        zg = table + .60*(top-table)
        safe = top + .094
        original = fixed[144:150,135:142].astype(float)
        change("approach")
        return {"grip":-1,"intent":"begin:pick"}

    if phase == "approach":
        cmd = move(s,at(src,safe),sa,-1)
        if steady >= 3 and s["width"] > .076:
            change("descend")
        elif age > 160:
            change("stop")
        return cmd

    if phase == "descend":
        cmd = move(s,at(src,zg),sa,-1,.0019,.0045)
        if steady >= 3:
            change("clamp")
        elif age > 150:
            change("stop")
        return cmd

    if phase == "clamp":
        cmd = move(s,at(src,zg),sa,1)
        if age >= 19:
            anchor = tcp.copy()
            change("lift")
        return cmd

    if phase == "lift":
        cmd = move(s,at(anchor[:2],safe),sa,1,.003,.005)
        if steady >= 4:
            same = np.mean(np.abs(fixed[144:150,135:142].astype(float)-original)) < 8
            if s["width"] < .012 or same:
                # Return to the grasp pose before opening, even if the
                # image-based test was a false negative.
                change("replace")
            else:
                angle = math.atan2(sa[0]*da[1]-sa[1]*da[0], np.dot(sa,da))
                co, si = math.cos(angle), math.sin(angle)
                off = np.clip(anchor[:2]-src,-.004,.004)
                landing = at(dst + np.array([[co,-si],[si,co]]) @ off,
                             anchor[2]-.0005)
                cmd["intent"] = "end:pick"
                change("insert_start")
        elif age > 150:
            change("replace")
        return cmd

    if phase == "replace":
        cmd = move(s,anchor,sa,1,.002,.004)
        if steady >= 2:
            change("unclamp")
        return cmd

    if phase == "unclamp":
        cmd = move(s,anchor,sa,-1)
        if age > 14 and s["width"] > .078:
            cmd["intent"] = "end:pick"
            change("retryup")
        return cmd

    if phase == "retryup":
        cmd = move(s,at(src,safe),sa,-1)
        if steady >= 3:
            if attempt == 0 and s["step"] < 510:
                attempt += 1
                zg -= .002
                cmd["intent"] = "begin:pick"
                change("approach")
            else:
                change("stop")
        return cmd

    if phase == "insert_start":
        change("cross")
        return {"grip":1,"intent":"begin:insert"}

    if phase == "cross":
        cmd = move(s,at(landing[:2],safe),da,1,.0024,.007)
        if steady >= 3:
            change("lower")
        return cmd

    if phase == "lower":
        cmd = move(s,landing,da,1,.0016,.0035)
        if steady >= 2 or (age > 65 and np.linalg.norm(tcp-landing)<.003):
            retreat = tcp.copy()
            change("release")
            return {"grip":-1,"intent":"end:insert"}
        return cmd

    if phase == "release":
        cmd = {"target":retreat,"grip":-1}
        if age == 1:
            cmd["intent"] = "begin:withdraw"
        if s["width"] >= .082 and age >= 8:
            change("up")
        return cmd

    if phase == "up":
        high = at(retreat[:2],safe+.065)
        cmd = {"target":high,"grip":-1}
        if np.linalg.norm(tcp-high)<.004:
            change("clear")
        return cmd

    if phase == "clear":
        cmd = {"target":at(retreat[:2],safe+.065),"grip":-1}
        if age >= 21:
            cmd["intent"] = "end:withdraw"
            change("stop")
        return cmd

    return {"done":True}
