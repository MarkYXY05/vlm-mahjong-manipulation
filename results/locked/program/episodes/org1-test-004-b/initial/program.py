import numpy as np
import math

phase = "init"
age = 0
tries = 0
src = None
dst = None
pick_axis = 0.
place_axis = 0.
seat = None
hold = None
offset = None
clear = None

def ray(s, name, uv):
    cam = s["cameras"][name]
    f = 384. / math.tan(math.radians(cam["fov_deg"]) / 2.)
    u, v = uv
    d = np.array(cam["R"]) @ np.array([(383.5-u)/f, (383.5-v)/f, -1.])
    return np.array(cam["origin"]), d

def stereo(s, a, b):
    p, d = ray(s, "fixed", a)
    q, e = ray(s, "wrist", b)
    A = np.column_stack((d, -e))
    t = np.linalg.pinv(A) @ (q-p)
    return (p+t[0]*d+q+t[1]*e)*.5

def top_axis(s, a, b, z):
    p, d = ray(s, "wrist", a)
    q, e = ray(s, "wrist", b)
    edge = q+e*((z-q[2])/e[2])-p-d*((z-p[2])/d[2])
    return math.atan2(-edge[0], edge[1])

def goto(name):
    global phase, age
    phase = name
    age = 0

def up(p, h):
    return p + np.array([0., 0., h])

def command(s, goal, axis, grip, speed):
    tcp = np.array(s["tcp"])
    v = goal-tcp
    pads = np.array(s["pads"])
    d = pads[1]-pads[0]
    err = axis-math.atan2(d[1], d[0])
    err = (err+math.pi/2) % math.pi-math.pi/2
    x,y,z,w = s["quat"]
    ez = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
    r = .65*np.cross(ez, np.array([0.,0.,-1.]))
    r[2] = .65*err
    r *= min(1., .07/max(1.e-8,np.linalg.norm(r)))
    return {"delta": v*min(1.,speed/max(1.e-8,np.linalg.norm(v))),
            "rot": r, "grip":grip}, np.linalg.norm(v), abs(err)

def act(s, fixed, wrist):
    global age, tries, src, dst, pick_axis, place_axis, seat, hold, offset, clear
    if phase == "init":
        src = stereo(s,(408,410),(343,316))
        b = stereo(s,(485,512),(227,67))
        c = stereo(s,(561,513),(108,66))
        dst = .5*(b+c)
        pick_axis = top_axis(s,(322,297),(367,305),src[2])
        place_axis = top_axis(s,(203,50),(251,53),dst[2])
        seat = up(src,-.014)
        goto("approach")
    age += 1
    tcp = np.array(s["tcp"])

    if phase == "approach":
        cmd, dist, ang = command(s,up(seat,.085),pick_axis,-1,.011)
        if age == 1:
            cmd["intent"] = "begin:pick"
        if dist < .003 and ang < .035 and s["width"] > .075:
            goto("lower")
        return cmd

    if phase == "lower":
        cmd, dist, ang = command(s,seat,pick_axis,-1,.0038)
        if dist < .0016:
            goto("close")
        return cmd

    if phase == "close":
        cmd, dist, ang = command(s,seat,pick_axis,1,.002)
        if age >= 22:
            if .011 < s["width"] < .055:
                # Preserve the measured top-to-TCP vertical offset.
                offset = tcp[2]-src[2]
                hold = tcp.copy()
                goto("raise")
            else:
                cmd["intent"] = "end:pick"
                tries += 1
                goto("retry")
        return cmd

    if phase == "retry":
        cmd, dist, ang = command(s,up(seat,.085),pick_axis,-1,.005)
        if dist < .003:
            if tries >= 2:
                goto("stop")
            else:
                seat = up(src,-.020)
                goto("approach")
        return cmd

    if phase == "raise":
        cmd, dist, ang = command(s,up(hold,.09),pick_axis,1,.005)
        if s["width"] < .010:
            cmd["intent"] = "end:pick"
            goto("stop")
        elif dist < .003:
            cmd["intent"] = "end:pick"
            goto("carry")
        return cmd

    if phase == "carry":
        cmd, dist, ang = command(s,up(dst,offset+.09),place_axis,1,.009)
        if age == 1:
            cmd["intent"] = "begin:insert"
        if dist < .0025 and ang < .025:
            goto("insert")
        return cmd

    if phase == "insert":
        goal = up(dst,offset-.0005)
        cmd, dist, ang = command(s,goal,place_axis,1,
                                  .004 if tcp[2]-goal[2] > .025 else .0016)
        if dist < .0014 or (age > 75 and dist < .003):
            hold = tcp.copy()
            goto("release")
        return cmd

    if phase == "release":
        cmd, dist, ang = command(s,hold,place_axis,-1,.001)
        if s["width"] > .083 and age >= 8:
            cmd["intent"] = "end:insert"
            clear = up(tcp,.115)
            goto("withdraw")
        return cmd

    if phase == "withdraw":
        cmd, dist, ang = command(s,clear,place_axis,-1,.007)
        if age == 1:
            cmd["intent"] = "begin:withdraw"
        if dist < .003:
            goto("clearhold")
        return cmd

    if phase == "clearhold":
        cmd, dist, ang = command(s,clear,place_axis,-1,.003)
        if dist > .005:
            age = 0
        elif age >= 21:
            cmd["intent"] = "end:withdraw"
            goto("stop")
        return cmd

    return {"done":True}
