"""Independent reservations; markerless native VM scene, with a second asset stratum using permanent tile faces."""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse,csv,json,os
import numpy as np
import task_two_slot_v2 as vm

J=Path(os.environ["J"])
F=Path(os.environ["F"])
DATA=J/"markerless_f"
IDS=list(vm.OBJECT_NAMES)
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".part"+path.suffix);temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n");temp.replace(path)
def read(path):return json.loads(path.read_text())
def make_faces():
    p=DATA/"assets";p.mkdir(parents=True,exist_ok=True)
    for n in (1,2,3,4,5,6):
        for suit in ("dot","bamboo"):
            xml=ET.parse(F/"scene/assets/mahjong_tile_neutral.xml");body=xml.find(".//body[@name='object']")
            for g in list(body):
                if g.get("name","").startswith("pip"):body.remove(g)
            pattern={1:[(0,0)],2:[(-1,-1),(1,1)],3:[(-1,-1),(0,0),(1,1)],
                4:[(-1,-1),(-1,1),(1,-1),(1,1)],5:[(-1,-1),(-1,1),(1,-1),(1,1),(0,0)],
                6:[(-1,-1),(-1,0),(-1,1),(1,-1),(1,0),(1,1)]}[n]
            for k,(u,v) in enumerate(pattern):
                color=".80 .04 .02 1" if suit=="dot" else ".02 .41 .13 1"
                for face,sign in (("front",1),("back",-1)):
                    attr=dict(type="sphere",pos=f"{sign*.01019} {u*.0065} {v*.0105}",size=".00295")
                    if suit=="bamboo":attr=dict(type="capsule",fromto=f"{sign*.01019} {u*.0065} {v*.0105-.002} {sign*.01019} {u*.0065} {v*.0105+.002}",size=".0019")
                    ET.SubElement(body,"geom",dict(name=f"{face}_{k}",mass="0",contype="0",conaffinity="0",group="1",rgba=color,**attr))
            xml.write(p/f"{suit}{n}.xml")
def make_orders(split,i,r):
    allcases=[]
    seed=int(r["layout_seed"]);family=f"F-{r['family_id']}";rng=np.random.default_rng(seed);matching=i%2==0
    profile="near_fit_obstacle" if (not matching and i%6 in (3,5)) else ("near_fit_staggered" if i%4==2 else "ordinary")
    base=vm.make_entry(family,seed,'a',split,profile);layout=base["layout"]
    tight='a' if rng.random()<.5 else 'b'
    for side,slot in layout['slots'].items():
        g=float(rng.choice([.024,.027,.030])) if side==tight else float(rng.choice([.047,.055,.066]))
        slot.update(nominal_clear_gap_m=g,neighbor_center_distance_m=.030+g)
    suit="dot" if i%4 in (0,1) else "bamboo";mid=int(rng.choice([3,4]))
    ranks=[mid,mid-1,mid+1,mid-2,mid+2]
    if i%4>=2:ranks[1:]=ranks[3:]+ranks[1:3]
    if rng.random()<.5:ranks[1],ranks[2]=ranks[2],ranks[1]
    if rng.random()<.5:ranks[3],ranks[4]=ranks[4],ranks[3]
    faces={n:("neutral" if matching else suit+str(k)) for n,k in zip(IDS,ranks)}
    permit_box=("return" if i%6==5 else "fixed") if "obstacle" in layout else "none"
    for side in ("a","b"):
        idx=(1,2) if side=="a" else (3,4);direction="left" if side=="a" else "right"
        dest=f"the pair on the {direction} in the fixed view" if matching else f"the {ranks[idx[0]]}-{suit} and {ranks[idx[1]]}-{suit} tiles"
        loose="loose tile" if matching else f"loose {mid}-{suit} tile"
        language=f"Insert the {loose} between {dest}. Move the target outer tiles only as needed for clearance, close that row, withdraw, and keep the other pair in place and upright."
        if permit_box=='return':language+=" Move the amber blocker to a clear buffer if it blocks your route, then return it to its original position."
        if permit_box=='fixed':language+=" Go around the amber obstacle; leave it in place."
        allcases.append(dict(family_id=family,case_id=family+'-'+side,seed=seed,reservation=r['family_id'],split=split,
            layout=layout,slot=side,faces=faces,language=language,box_permission=permit_box,
            domain='vm_matched' if matching else 'face_relation',protected=IDS[1:]))
    return allcases
def register():
    if (DATA/"registry.json").exists():return
    make_faces();reservations=list(csv.DictReader((F/"handoff_inputs/reservations_train_validation.csv").open()))
    allcases=[]
    for split,count in [('train',24),('validation',6)]:
        cohort=[r for r in reservations if r['split']==split][-count:]
        for i,r in enumerate(cohort):
            allcases.extend(make_orders(split,i,r))
    write(DATA/"registry.json",dict(cases=allcases,marker=False,unit="all goals, branches, and retries share geometry family",
        budget=dict(policy_steps=240,stage_reobserve_after=30,first_steps=5,branch_steps=40,long_steps=80),
        intended_windows="first real live motor query of each stage (up to two distinct stage roots per order); 25% of entire roots by reservation order have 80-step follow-up",
        primary_split="24 train / 6 developer-validation families, from unused upper end of the shared published reservations. No sealed-test family.",
        evaluation="Both orders of all six registered validation families for every arm. Same actor seeds and time budget. Whole-work-order success evaluated after release, row closure, obstacle return if needed, and final withdrawal."))
def setup(e):
    from robosuite.models.objects import MujocoXMLObject
    from libero.libero.envs.base_object import OBJECTS_DICT
    vm.register_native_task();old=vm.make_task_spec
    def spec(_):
        s=vm.TaskSpec(vm.TASK_ID,e['seed'],e['language'].replace(';', ','),list(e['layout']['slots'][e['slot']]['center_xy']),e['layout'],vm.OBJECT_NAMES,vm.PROTECTED_NAMES,
            dict(vm.CRITERIA),e['slot'],e['layout']['slots'],tuple(e['layout']['slots'][e['slot']]['neighbors']))
        if 'obstacle' in s.layout:vm.check_box_clearance(s)
        return s
    class FaceTile(MujocoXMLObject):
        def __init__(self,name,joints=None):
            face=e['faces'][name];file=F/"scene/assets/mahjong_tile_neutral.xml" if face=="neutral" else DATA/"assets"/(face+".xml")
            super().__init__(str(file),name=name,joints=[dict(type='free',damping=.0005)] if joints is None else joints,obj_type='all',duplicate_collision_geoms=False)
            self.category_name='mahjong_two_slot_tile';self.rotation=(0.,0.);self.rotation_axis='z';self.object_properties={'vis_site_names':{}}
    OBJECTS_DICT['mahjong_two_slot_tile']=FaceTile
    vm.make_task_spec=spec
    try:
        np.random.seed(e['seed']);env,s=vm.make_native_task(e);obs=env.reset()
    finally:vm.make_task_spec=old
    return env,obs,env.physical_monitor,s
if __name__=="__main__":register()
