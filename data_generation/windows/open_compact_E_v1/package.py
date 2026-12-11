"""Read every real branch, recompute task and side labels, and export train/val/test manifests."""
import csv,itertools,json,os,zlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from layouts import P
from branches import read
from inputs import features
from metrics import measure,qualified
from source import write

SPLITS=("train","validation","test")
GROUPS=("open_left","open","close_left","close")
def csvout(path,rows):
    with path.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
def local(row,e,ref,stage,side):
    g=measure(row,e,ref,stage);i=0 if side=="left" else 1;target=i+1
    displacement=max(0.,.002-g["signed_neighbor_motion_m"][i])
    if stage=="open":
        error=displacement+max(0.,.016-g["margins_m"][i])
        angle=e["row_yaw_rad"];cross=np.array([np.cos(angle),np.sin(angle)])
        depth=abs((row["positions"][target,:2]-e["target_xy"])@cross)
        valid=g["base"][target] and not g["robot_contact"][target] and depth<=.020
    else:
        a=g["adjacent_m"][i];error=displacement+max(0.,a-.009)+max(0.,-.002-a)
        valid=(g["base"][target] and g["base"][0] and not g["robot_contact"][target] and not g["robot_contact"][0]
               and g["depth_spread_m"]<.012 and np.linalg.norm(row["positions"][0,:2]-e["target_xy"])<=.020)
    return float(error),bool(error<1e-7 and valid)
def audit_branch(folder,e,key,root,proposed):
    r=read(folder/"result.json");stage=key.split("_")[0];side="left" if key.endswith("_left") else "right"
    assert r["stage"]==stage and r["root_frame"]==root["frame"] and r["matched_reset_states"]==root["frame"]+1
    assert r["matched_history_frames"]==[root["frame"]-5,root["frame"]] and r["verified_prefix_substeps"]==25*root["frame"]+1
    with np.load(folder/"actions.npz") as a:
        actions=a["applied"];assert np.isfinite(actions).all()
        np.testing.assert_array_equal(actions[:r["first_steps"]],proposed[:r["first_steps"]])
        seeds=a["seeds"].tolist()
    assert len(actions)==r["steps"]
    with np.load(folder/"physics.npz") as z:raw={k:z[k] for k in z.files}
    times=raw["t"];assert len(times)==25*r["steps"]+1 and np.allclose(np.diff(times),.002,atol=1e-9,rtol=0)
    rows=[{k:a[t] for k,a in raw.items()} for t in range(0,len(times),25)]
    ref=root["reference_axial_m"];g0=measure(rows[0],e,ref,stage)
    assert g0==root["initial"];g1=measure(rows[-1],e,ref,stage);y=r["labels"]["40"]
    assert g1==y["geometry"] and abs(g0["error_m"]-g1["error_m"]-y["progress_m"])<1e-9
    assert not raw["side_support"][0,:3].any()
    falls=[]
    for obj in range(3):
        mask=raw["side_support"][:,obj];starts=np.flatnonzero(mask & ~np.r_[False,mask[:-1]]);ends=np.flatnonzero(mask & ~np.r_[mask[1:],False])
        falls.append(any(times[j]-times[i]>=.12-1e-10 for i,j in zip(starts,ends)))
    assert falls==y["violation"]
    active=np.array(r["active_mask"]);active_falls=np.array(falls)[active]
    assert qualified(rows,e,ref,stage,active_falls)==y["stage_success"]
    dwell=5 if stage=="open" else 20
    remaining,instant=zip(*(local(row,e,ref,stage,side) for row in rows))
    ok=bool(all(instant[-dwell:]) and not active_falls.any())
    return dict(k=r["candidate"],steps=r["steps"],first_steps=r["first_steps"],short=r["short_prefix"],
        progress_m=y["progress_m"],success=y["stage_success"],anytime_success=y["ever_stage_success"],useful=y["useful"],fall=bool(active_falls.any()),
        fall_incoming=falls[0],fall_left=falls[1],fall_right=falls[2],side_progress_m=remaining[0]-remaining[-1],side_success=ok,
        clear_end_mm=1000*g1["clear_m"],gap_left_end_mm=1000*g1["adjacent_m"][0],gap_right_end_mm=1000*g1["adjacent_m"][1],
        video=(folder/"dual.mp4").relative_to(P).as_posix(),result=(folder/"result.json").relative_to(P).as_posix()),seeds
def package():
    cfg=read(P/"protocol.json");families=cfg["families"]
    sets={s:{e["family"] for e in families if e["split"]==s} for s in SPLITS}
    assert [len(sets[s]) for s in SPLITS]==[28,6,6] and len(set.union(*sets.values()))==40
    data=defaultdict(list);candidates=[];windows=[];episodes=[];visuals=[];pairs=[];video=[];excluded=[]
    for e in families:
        name=e["family"];split=e["split"];f=P/"families"/name;s=read(f/"source.json")
        s["roots"].update(read(f/"source_first.json")["roots"])
        video.append(((f/"source.mp4").relative_to(P).as_posix(),s["steps"]+1))
        checks=s["checks"];op=checks.get("open",{});cl=checks.get("close",{});ins=checks.get("insertion",{})
        with np.load(f/"source.npz") as z:
            pos=z["positions"][:,:3,:2];ph=z["phases"];contacts=z["robot_contact"]
            from metrics import axial
            initial_clear=float((z["footprint"][12,2]@np.array([-np.sin(e["row_yaw_rad"]),np.cos(e["row_yaw_rad"])] )).min()-(z["footprint"][12,1]@np.array([-np.sin(e["row_yaw_rad"]),np.cos(e["row_yaw_rad"])] )).max())
        assert initial_clear<.032 and len(ph)==s["steps"]
        def pair(g):return g.get("geometry",{}).get("signed_neighbor_motion_m",[None,None])
        o=pair(op);h=pair(cl);endg=cl.get("geometry",{});contact_both={}
        for st in ("open","close"):
            hits=[]
            for sign,obj in ((-1,1),(1,2)):
                mask=np.flatnonzero(ph==f"{st}_slide_{sign}")+1
                hits.append(bool(len(mask) and contacts[mask,obj].any()))
            contact_both[st]=all(hits)
        if op.get("qualified"):assert contact_both["open"] and min(o)>=.002
        if cl.get("qualified"):assert ins["success"] and contact_both["close"] and min(h)>=.002 and max(endg["adjacent_m"])<=.009001
        eps=dict(family=name,split=split,faces=" ".join(e["faces"]),background=e["background_count"],initial_clear_mm=initial_clear*1000,
            open_done=bool(op.get("qualified")),open_end=op.get("frame"),opened_clear_mm=1000*op["geometry"]["clear_m"] if op else None,
            open_left_motion_mm=1000*o[0] if o[0] is not None else None,open_right_motion_mm=1000*o[1] if o[1] is not None else None,
            inserted=bool(ins.get("success")),stable_insert_frame=ins.get("frame"),close_done=bool(cl.get("qualified")),close_end=cl.get("frame"),
            close_left_motion_mm=1000*h[0] if h[0] is not None else None,close_right_motion_mm=1000*h[1] if h[1] is not None else None,
            adjacent_end_mm=[1000*x for x in endg.get("adjacent_m",[])],both_contact_open=contact_both["open"],both_contact_close=contact_both["close"],
            source_video=(f/"source.mp4").relative_to(P).as_posix(),source_trace=(f/"source.npz").relative_to(P).as_posix(),reason=s["reason"])
        episodes.append(eps)
        for key in GROUPS:
            stage=key.split("_")[0];side="left" if key.endswith("_left") else "right"
            root=s["roots"].get(key);g=f/key
            if root is None:
                excluded.append(dict(family=name,key=key,reason=s["reason"] or "unreached"));continue
            try:
                x,detail=features(f,s,key)
                estimate=np.array(detail["visual_top_world"])[:,:2]
                true=pos[root["frame"]];err=np.linalg.norm(estimate-true,axis=1)
                nearest=np.linalg.norm(estimate[:,None]-true[None],axis=2).argmin(1).tolist()
                identity_ok=bool(err.max()<=.012 and nearest==[0,1,2])
                detail.update(max_root_error_mm=float(err.max()*1000),nearest=nearest,passed=identity_ok)
                visuals.append(dict(family=name,key=key,**detail))
            except ValueError as exc:
                identity_ok=False;visuals.append(dict(family=name,key=key,passed=False,reason=str(exc)))
            for kind in (("natural",) if side=="left" else ("natural","controlled")):
                group=g/kind;rid=f"{name}-{key}-{kind}";items=[]
                if not (group/"proposals.npz").is_file():
                    excluded.append(dict(family=name,key=rid,reason="proposals absent"));continue
                with np.load(group/"proposals.npz") as z:proposal=z["chunks"][:,:5];seeds=z["seeds"]
                assert len({a.tobytes() for a in proposal})==4
                common=dict(root=rid,family=name,split=split,stage=stage,side=side,source=kind,frame=root["frame"])
                continuation=None
                for k in range(4):
                    dest=group/f"c{k}"
                    if not (dest/"result.json").is_file():continue
                    row,seedseq=audit_branch(dest,e,key,root,proposal[k])
                    if kind=="natural":
                        assert seedseq[0]==seeds[k]
                        if continuation is None:continuation=seedseq[1:]
                        assert continuation==seedseq[1:]
                    rr=dict(**common,**row);items.append(rr);candidates.append(rr);video.append((rr["video"],rr["steps"]+1))
                strict=len(items)==4 and all(r["steps"]==40 and r["first_steps"]==5 for r in items) and identity_ok
                windows.append(dict(**common,branches=len(items),strict=strict,reason=None if strict else ("visual identity" if not identity_ok else "missing or incomplete prefix/horizon"),
                    success=sum(r["success"] for r in items),fallen=sum(r["fall"] for r in items),local_success=sum(r["side_success"] for r in items)))
                if not strict:continue
                for a,b in itertools.combinations(items,2):
                    if a["fall"]!=b["fall"] and a["success"]==b["success"] and abs(a["progress_m"]-b["progress_m"])<=.002:
                        safe,unsafe=(b,a) if a["fall"] else (a,b)
                        pairs.append(dict(**common,safe=safe["k"],unsafe=unsafe["k"],diff_mm=1000*abs(a["progress_m"]-b["progress_m"]),safe_video=safe["video"],unsafe_video=unsafe["video"]))
                out=P/"compact"/kind;out.mkdir(parents=True,exist_ok=True)
                # The third role bit marks which outer tile is under manipulation at the causal root.
                x["roles"]=np.array([[1,0,0],[0,1,int(side=="left")],[0,1,int(side=="right")]],np.float32)
                archive=out/(rid+".npz")
                np.savez_compressed(archive,**x,actions=proposal.astype(np.float32),noise_seeds=seeds,progress=np.array([r["progress_m"] for r in items],np.float32),
                    progress_valid=np.ones(4,bool),useful=np.array([r["useful"] for r in items]),violation=np.array([[r["fall_incoming"],r["fall_left"],r["fall_right"]] for r in items],bool))
                buf=archive.read_bytes()
                data[kind,split].append(dict(root_id=rid,family_id=name,episode_id=name,geometry_id=name,stage=stage,side=side,policy_prompt=root["prompt"],
                    object_ids=["incoming","left","right"],source_kind="natural_policy" if kind=="natural" else "controlled_first_prefix",
                    archive=archive.name,archive_receipt=dict(bytes=len(buf),crc32="%08x"%(zlib.crc32(buf)&0xffffffff)),restore_verified=True,
                    candidate_seeds=seeds.tolist(),observation_end_time_s=root["t_s"],branch_start_time_s=root["t_s"]))
    for kind in ("natural","controlled"):
        for split in SPLITS:
            rec=data[kind,split]
            write(P/"compact"/kind/(split+".json"),dict(schema="libero_mahjong_critic_v1",split=split,data_kind="real_simulator_branches",k=4,
                 generator_id=("frozen-pi05-libero-row-stage-E" if kind=="natural" else "registered-teacher-prefix-variants-E"),
                 label_version="E-v1-native-2s-stage-error-reduction-and-active-fall",records=rec,
                 sensor_contract=dict(scope="deployable",goal_source="task_spec",object_localization="image_tracker",object_feature_sources=["rgb_estimate","rgb_estimate"],
                    goal_encoding="Old eight channels with visual midpoint and explicit two appended open/close bits; third role bit identifies the current outer tile.")))
    csvout(P/"episodes.csv",episodes);csvout(P/"roots.csv",windows);csvout(P/"candidates.csv",candidates)
    if pairs:csvout(P/"matched_pairs.csv",pairs)
    write(P/"visual_audit.json",visuals);write(P/"missing_windows.json",excluded)
    for split in SPLITS:
        (P/(split+"_episodes.jsonl")).write_text("".join(json.dumps(e)+"\n" for e in episodes if e["split"]==split))
    summary={}
    for split in SPLITS:
        summary[split]={}
        for st in ("open","close"):
            z=[r for r in candidates if r["split"]==split and r["stage"]==st];w=[r for r in windows if r["split"]==split and r["stage"]==st]
            summary[split][st]=dict(families=len(sets[split]),actual_families=len({r["family"] for r in z}),candidates=len(z),short=sum(r["short"] for r in z),
                natural=sum(r["source"]=="natural" for r in z),controlled=sum(r["source"]=="controlled" for r in z),
                strict_candidates=sum(4*r["strict"] for r in w),reached_first=sum(r["side"]=="left" and r["source"]=="natural" for r in w),
                reached_second=sum(r["side"]=="right" and r["source"]=="natural" for r in w))
    write(P/"summary.json",dict(by_split=summary,episodes=len(episodes),complete_chains=sum(r["close_done"] for r in episodes),raw_candidates=len(candidates),
        groups=len(windows),strict_groups=sum(r["strict"] for r in windows),visual_failures=sum(not r["passed"] for r in visuals),
        matched_pairs=len(pairs),natural_groups={s:len(data["natural",s]) for s in SPLITS},controlled_groups={s:len(data["controlled",s]) for s in SPLITS}))
    from stage_exports import write_stage_views
    write_stage_views(P,families)
    write(P/"video_queue.json",video)
    print("exported",len(candidates),"branches",len(windows),"K4 blocks",flush=True)
if __name__=="__main__":package()
