phase = "init"
age = 0
src = None
dst = None
pin = 0.
seat = 0.
high = 0.
hold = None
route = None
count = 0
retry = 0

def ray(cam,u,v):
    f=384/math.tan(math.radians(cam["fov_deg"])*.5)
    d=np.array(cam["R"]) @ np.array([(383.5-u)/f,(383.5-v)/f,-1.])
    return np.array(cam["origin"]),d

def change(p):
    global phase,age,count
    phase=p
    age=0
    count=0

def go(t,xy,z,g,speed=.0115):
    d=np.array([xy[0],xy[1],z])-t
    d*=min(1.,speed/max(1.e-8,np.linalg.norm(d)))
    return dict(delta=d,grip=g)

def near(t,xy,z,e=.002):
    return np.linalg.norm(t[:2]-xy[:2])<e and abs(t[2]-z)<e

def act(s,fixed,wrist):
    global phase,age,src,dst,pin,seat,high,hold,route,count,retry
    t=np.array(s["tcp"])
    age+=1
    if phase=="init":
        fc=s["cameras"]["fixed"]
        o,d=ray(fc,386.,424.)
        p,e=ray(s["cameras"]["wrist"],381.,509.)
        ab=np.linalg.pinv(np.column_stack((d,-e)))@(p-o)
        src=.5*(o+d*ab[0]+p+e*ab[1])
        table=s["table"][2]
        if not .028<src[2]-table<.052:
            change("stop")
            return dict(intent="end:pick",grip=-1)
        row=[]
        for u,v in [(467.,490.),(563.,484.)]:
            a,b=ray(fc,u,v)
            row.append(a+b*((src[2]-a[2])/b[2]))
        dst=(row[0]+row[1])*.5
        if abs(row[0][1]-row[1][1])<.067:
            change("stop")
            return dict(intent="end:pick",grip=-1)
        pin=src[2]-.015
        high=table+.123
        route=np.array([src[0],dst[1]])
        change("down")
    if phase=="down":
        c=go(t,src,pin,-1,.007 if t[2]<pin+.018 else .0115)
        if near(t,src,pin,.0018): change("close")
        elif age>170: change("failpick")
        return c
    if phase=="close":
        c=go(t,src,pin,1)
        if age>=24:
            if .014<s["width"]<.041:
                seat=t[2]-.0004
                change("lift")
            elif retry==0:
                retry=1
                change("reset")
            else: change("failpick")
        return c
    if phase=="reset":
        c=go(t,src,pin+.05,-1)
        if near(t,src,pin+.05) and s["width"]>.082: change("down")
        elif age>100: change("failpick")
        return c
    if phase=="lift":
        c=go(t,src,high,1,.008)
        if s["width"]<.013 or age>180: change("failpick")
        elif near(t,src,high,.003):
            c["intent"]="end:pick"
            change("around")
        return c
    if phase=="around" or phase=="across":
        first=phase=="around"
        xy=route if first else dst
        c=go(t,xy,high,1)
        if first and age==1: c["intent"]="begin:insert"
        if s["width"]<.013 or age>175: change("failinsert")
        elif near(t,xy,high):
            change("across" if first else "lower")
        return c
    if phase=="lower":
        c=go(t,dst,seat,1,.0035 if t[2]<seat+.014 else .009)
        if near(t,dst,seat,.0018):
            count+=1
        else: count=0
        if count>=3 or (age>125 and near(t,dst,seat,.003)):
            hold=t.copy()
            change("release")
        elif age>175 or s["width"]<.013: change("failinsert")
        return c
    if phase=="release":
        c=dict(target=hold,grip=-1)
        if s["width"]>=.086 or age>40:
            c["intent"]="end:insert"
            change("withdraw")
        return c
    if phase=="withdraw":
        z=high+.046
        c=go(t,hold,z,-1)
        if age==1: c["intent"]="begin:withdraw"
        if near(t,hold,z,.004): count+=1
        else: count=0
        if count>=21 or age>180:
            c["intent"]="end:withdraw"
            change("stop")
        return c
    if phase=="failpick" or phase=="failinsert":
        marker="end:pick" if phase=="failpick" else "end:insert"
        change("stop")
        return dict(intent=marker)
    return dict(done=True)
