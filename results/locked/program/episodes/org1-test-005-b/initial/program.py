import numpy as np
import math

phase = "init"
age = 0
tries = 0
src = None
dst = None
pick_z = 0.
held_z = 0.
carry_z = 0.
row_yaw = 0.
src_yaw = 0.
anchor = None
settle = 0

def ray(cam, uv):
    f = 384. / math.tan(math.radians(cam["fov_deg"]) / 2.)
    d = np.array(cam["R"]) @ np.array([(383.5-uv[0])/f,
                                        (383.5-uv[1])/f, -1.])
    return np.array(cam["origin"]), d / np.linalg.norm(d)

def top(s, a, b):
    p, d = ray(s["cameras"]["fixed"], a)
    q, e = ray(s["cameras"]["wrist"], b)
    M = np.column_stack((d, -e))
    t = np.linalg.pinv(M) @ (q-p)
    return (p + t[0]*d + q + t[1]*e)*.5

def wrist_feature(im, uv, slope):
    # Refine the annotated white top using only its local patch.
    u, v = (uv[0]-.999)/3., (uv[1]-.999)/3.
    y, x = np.indices(im.shape[:2])
    a = im.astype(float)
    mask = ((abs(x-u)<10) & (abs(y-v)<6) &
            (a[:,:,0]>196) & (a[:,:,1]>192) & (a[:,:,2]>165) &
            ((a[:,:,0]-a[:,:,2])<55))
    yy, xx = mask.nonzero()
    if len(xx) >= 35 and xx.ptp() >= 11:
        cx, cy = xx.mean(), yy.mean()
        if abs(cx-u)<2 and abs(cy-v)<2:
            # White face omits a narrow green band on its rear edge.
            uv = (3*cx+1, 3*cy+2.5)
            h = ((xx-cx)*(yy-cy)).sum()/max(1., ((xx-cx)**2).sum())
            if abs(h-slope)<.10:
                slope = .5*(slope+h)
    return uv, slope

def goto(name):
    global phase, age, settle
    phase, age, settle = name, 0, 0

def at(p, goal, tol=.003):
    global settle
    if np.linalg.norm(p-goal)<tol:
        settle += 1
    else:
        settle = 0
    return settle >= 3

def xyz(pt, z):
    return np.array([pt[0], pt[1], z])

def act(s, fixed, wrist):
    global age, tries, src, dst, pick_z, held_z, carry_z
    global row_yaw, src_yaw, anchor
    p = np.array(s["tcp"])
    floor = s["table"][2]
    if phase == "init":
        F = [(368,404),(493,488),(567,492)]
        W = [(412,330),(210,120),(93,111)]
        pts, angles = [], []
        for i in range(3):
            b, h = wrist_feature(wrist, W[i], [-.085,.09,.09][i])
            t = top(s, F[i], b)
            pts.append(t)
            # A short image tangent on the top plane, transformed to world.
            o, d = ray(s["cameras"]["wrist"], b)
            o, e = ray(s["cameras"]["wrist"], (b[0]+20,b[1]+20*h))
            vec = (t[2]-o[2])*(e/e[2]-d/d[2])
            angles.append(math.atan2(vec[1],vec[0])+math.pi/2)
        src = pts[0]
        dst = (pts[1]+pts[2])*.5
        src_yaw = angles[0]
        row_yaw = .5*(angles[1]+angles[2])
        pick_z = np.clip(src[2]-.013, floor+.018, floor+.04)
        carry_z = max(src[2],dst[2])+.104
        goto("approach")
        return {"grip":-1,"intent":"begin:pick"}

    age += 1
    jaw = np.array(s["pads"][1])-np.array(s["pads"][0])
    yaw = math.atan2(jaw[1],jaw[0])
    desired = src_yaw if phase in ("approach","down","close","lift","retry") else row_yaw
    err = (desired-yaw+math.pi/2)%math.pi-math.pi/2
    x,y,z,w = s["quat"]
    up = -np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
    r = .45*np.cross(up, [0.,0.,1.])
    r[2] = .48*err
    r *= min(1.,.078/max(1e-8,np.linalg.norm(r)))
    cmd = {"rot":r,"grip":-1}
    goal = p.copy()

    if phase == "approach":
        goal = xyz(src,carry_z)
        if at(p,goal) and abs(err)<.04 and s["width"]>.075:
            goto("down")
    elif phase == "down":
        goal = xyz(src,pick_z)
        if at(p,goal,.0019):
            held_z = p[2]
            goto("close")
    elif phase == "close":
        goal = xyz(src,pick_z)
        cmd["grip"] = 1
        if age>=20:
            goto("lift")
    elif phase == "lift":
        cmd["grip"] = 1
        goal = xyz(src,carry_z)
        if at(p,goal):
            cmd["intent"] = "end:pick"
            if .011 < s["width"] < .048:
                goto("start_insert")
            elif tries<1:
                tries += 1
                pick_z -= .003
                goto("retry")
            else:
                goto("stop")
    elif phase == "retry":
        goal = xyz(src,carry_z)
        if age>=16:
            cmd["intent"] = "begin:pick"
            goto("approach")
    elif phase == "start_insert":
        cmd["grip"] = 1
        cmd["intent"] = "begin:insert"
        goto("bypass")
    elif phase == "bypass":
        cmd["grip"] = 1
        goal = np.array([src[0],dst[1],carry_z])
        if at(p,goal):
            goto("over")
    elif phase == "over":
        cmd["grip"] = 1
        goal = xyz(dst,carry_z)
        if at(p,goal,.002) and abs(err)<.03:
            goto("seat")
    elif phase == "seat":
        cmd["grip"] = 1
        goal = xyz(dst,held_z+.0005)
        if at(p,goal,.0015):
            anchor = p.copy()
            cmd["intent"] = "end:insert"
            goto("release")
        else:
            goal[2] = max(goal[2],p[2]-.005)
    elif phase == "release":
        goal = anchor
        cmd["rot"] = [0,0,0]
        if age==1:
            cmd["intent"] = "begin:withdraw"
        if age>=10 and s["width"]>.082:
            goto("withdraw")
    elif phase == "withdraw" or phase == "clear":
        goal = xyz(anchor,carry_z+.04)
        cmd["rot"] = [0,0,0]
        if phase=="withdraw" and at(p,goal):
            goto("clear")
        elif phase=="clear" and at(p,goal) and age>=22:
            cmd["intent"] = "end:withdraw"
            goto("stop")
    else:
        return {"done":True}

    if age>160 or s["step"]>=975:
        return {"done":True}
    cmd["target"] = goal
    return cmd
