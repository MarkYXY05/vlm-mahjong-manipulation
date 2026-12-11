import numpy as np
import math

phase = "init"
age = 0
tries = 0
src = None
dst = None
a_src = 0.0
a_dst = 0.0
grab = None
seat = None

def ray(cam, u, v):
    f = 384.0 / math.tan(math.radians(cam["fov_deg"]) * 0.5)
    d = np.array(cam["R"]) @ np.array([(383.5-u)/f, (383.5-v)/f, -1.0])
    return np.array(cam["origin"]), d

def stereo(s, uv, ab):
    p, d = ray(s["cameras"]["fixed"], *uv)
    q, e = ray(s["cameras"]["wrist"], *ab)
    m = np.column_stack((d, -e))
    t = np.linalg.pinv(m) @ (q-p)
    return (p + t[0]*d + q + t[1]*e)*0.5

def plane(s, u, v, z):
    p, d = ray(s["cameras"]["fixed"], u, v)
    return p + (z-p[2])/d[2]*d

def thin_angle(s, u, v, U, V, z):
    edge = plane(s, U, V, z)-plane(s, u, v, z)
    return math.atan2(edge[0], -edge[1])

def change(p):
    global phase, age
    phase = p
    age = 0

def high(p):
    return p + np.array([0., 0., .112])

def drive(s, p, a, g):
    tcp = np.array(s["tcp"])
    d = p-tcp
    pads = np.array(s["pads"])
    axis = pads[1]-pads[0]
    err = a-math.atan2(axis[1], axis[0])
    err = math.atan2(math.sin(err), math.cos(err))
    x,y,z,w = s["quat"]
    ez = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
    rot = .65*np.cross(ez, np.array([0.,0.,-1.]))
    rot[2] = .65*err
    rot *= min(1., .075/max(.00001,np.linalg.norm(rot)))
    cmd = {"target": p.tolist(), "rot":rot.tolist(), "grip":g}
    return cmd, np.linalg.norm(d)<.0025 and abs(err)<.035

def act(s, fixed, wrist):
    global src, dst, a_src, a_dst, grab, seat, tries, age
    tcp = np.array(s["tcp"])
    if phase == "init":
        src = stereo(s,(401,411),(354,311))
        one = stereo(s,(194,484),(687,132))
        four = stereo(s,(295,490),(520,117))
        dst = (one+four)*.5
        a_src = thin_angle(s,389,405,415,408,src[2])
        a_dst = thin_angle(s,181,477,209,478,dst[2])
        grab = src.copy()
        grab[2] -= .013
        change("approach")
        return {"grip":-1,"intent":"begin:pick"}

    age += 1
    if phase == "approach":
        c,ok = drive(s,high(src),a_src,-1)
        if ok and s["width"]>.077:
            change("descend")
        return c

    if phase == "descend":
        c,ok = drive(s,grab,a_src,-1)
        if ok:
            change("close")
        return c

    if phase == "close":
        c,ok = drive(s,grab,a_src,1)
        if age >= 24:
            if s["width"] < .011:
                c["intent"] = "end:pick"
                change("retry")
            else:
                seat = dst + (tcp-src)
                seat[2] -= .0006
                change("lift")
        return c

    if phase == "retry":
        c,ok = drive(s,high(src),a_src,-1)
        if ok and s["width"]>.077:
            tries += 1
            if tries >= 2:
                change("finished")
            else:
                grab[2] = max(s["table"][2]+.016,grab[2]-.004)
                c["intent"] = "begin:pick"
                change("descend")
        return c

    if phase == "lift":
        c,ok = drive(s,high(grab),a_src,1)
        if ok:
            c["intent"] = "end:pick"
            if s["width"] < .011:
                change("retry")
            else:
                change("start_transfer")
        return c

    if phase == "start_transfer":
        c,ok = drive(s,high(seat),a_dst,1)
        c["intent"] = "begin:insert"
        change("transfer")
        return c

    if phase == "transfer":
        c,ok = drive(s,high(seat),a_dst,1)
        if ok:
            change("lower")
        return c

    if phase == "lower":
        p = seat.copy()
        p[2] = max(seat[2], tcp[2]-.004)
        c,ok = drive(s,p,a_dst,1)
        if np.linalg.norm(tcp-seat)<.0016:
            change("settle")
        return c

    if phase == "settle":
        c,ok = drive(s,seat,a_dst,1)
        if age >= 4:
            change("release")
        return c

    if phase == "release":
        c,ok = drive(s,seat,a_dst,-1)
        if age >= 12 and s["width"]>.082:
            c["intent"] = "end:insert"
            change("start_up")
        return c

    if phase == "start_up":
        c,ok = drive(s,high(seat),a_dst,-1)
        c["intent"] = "begin:withdraw"
        change("up")
        return c

    if phase == "up":
        c,ok = drive(s,high(seat),a_dst,-1)
        if ok:
            change("clear")
        return c

    if phase == "clear":
        c,ok = drive(s,high(seat),a_dst,-1)
        if not ok:
            age = 0
        if age >= 21:
            c["intent"] = "end:withdraw"
            change("finished")
        return c

    return {"done":True}
