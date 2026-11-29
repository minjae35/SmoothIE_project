"""When the 16-pair panel is inconclusive, audit the full small-angle pool.

Uses the same geometry rule, existing tmpfs maps and immutable raw archive.
Pairs that have too few distinct safe patch positions have an exact rejection
upper bound. Other pairs are tested until the object's eight witnesses exist
or the pool is exhausted. The original evaluation panel stays intact.
"""
import concurrent.futures
import hashlib
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from navi_panel import (NAV, META, MAPS, MAN, LOG, EXCLUDE, budget, convert, direction,
                        dump, frame_data, map_path, members, mk_paths, rt)


def candidates(todo):
    inventory=json.loads((MAN/"navi_members.json").read_text())
    pairs=defaultdict(list)
    frames={}
    for path in sorted(META.glob("*/*/annotations.json")):
        scene=str(path.parent.relative_to(META))
        obj=scene.split("/")[0]
        if obj not in todo:
            continue
        fs=json.loads(path.read_text())
        centers=np.array([-r.T@t for r,t in map(rt,fs)])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        angles=np.rad2deg(np.arccos(np.clip(centers@centers.T,-1,1)))
        for i,j in np.argwhere(np.triu((angles>=2)&(angles<10),1)):
            fa,fb=fs[i],fs[j]
            a,b=sorted((fa['filename'],fb['filename']))
            if a==b:
                continue
            ka,kb=mk_paths(scene,a),mk_paths(scene,b)
            if not all(k in inventory for k in [*ka.values(),*kb.values()]):
                continue
            rank=hashlib.sha256(f"{scene}/{a}|{scene}/{b}".encode()).hexdigest()
            pairs[obj].append((rank,scene,a,b,float(angles[i,j])))
            for f in (fa,fb):
                frames[mk_paths(scene,f['filename'])['rgb']]=f
    return pairs,frames


def complete_maps(frames):
    first=json.loads((NAV/"required.json").read_text())
    need={}
    for rgb,frame in frames.items():
        if rgb in first:
            continue
        scene=rgb.split('/images/')[0]
        need.update({path:(kind,rgb,frame) for kind,path in mk_paths(scene,frame['filename']).items()})
    estimate=sum(336*336*3+8192 for rgb in frames if rgb not in first)
    existing=sum(p.stat().st_blocks*512 for p in MAPS.rglob("*.npy"))
    if existing+estimate>8*2**30:
        raise RuntimeError("NAVI working data budget exceeded")
    budget(estimate)
    if not need:
        return
    jobs=set()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        def handle(key,m,data):
            item=need.pop(key,None)
            if item is None:
                return
            if len(jobs)>=16:
                done,_=concurrent.futures.wait(jobs,return_when=concurrent.futures.FIRST_COMPLETED)
                for job in done:
                    job.result()
                jobs.difference_update(done)
            jobs.add(pool.submit(convert,item,data.extractfile(m).read()))
        members(handle)
        for job in jobs:
            job.result()
    if need:
        raise RuntimeError(f"Missing members {len(need)}")


def assess_object(job):
    obj,rows,frames,previous=job
    @lru_cache(maxsize=64)
    def geometry(scene,name):
        return frame_data(scene,frames[mk_paths(scene,name)["rgb"]])
    @lru_cache(maxsize=None)
    def max_support(scene,name):
        safe=geometry(scene,name)[2]
        ys,xs=np.where(safe[2::4,2::4])
        return len(np.unique(((4*ys+2)//14)*24+(4*xs+2)//14))
    witnesses=[r for r in previous if r["eligible"]]
    clean_ids={r["id"] for r in previous}
    stats=Counter()
    for key,scene,a,b,ang in sorted(rows):
        if len(witnesses)>=8:
            break
        if key in clean_ids:
            continue
        stats["visited"]+=1
        # Bound only the SOURCE grid in each direction; both directions must pass.
        if min(max_support(scene,a),max_support(scene,b))<32:
            stats["upper_bound_rejected"]+=1
            continue
        src,tgt=geometry(scene,a),geometry(scene,b)
        n,oa,_=direction(src,tgt)
        rev,ob,_=direction(tgt,src)
        stats["projected"]+=1
        if min(n,rev)>=32:
            witnesses.append(dict(id=key,obj=obj,scene=scene,a=a,b=b,angle=ang,n_ab=n,n_ba=rev,overlap=(oa+ob)/2))
    return dict(obj=obj,passed=len(witnesses)>=8,witnesses=witnesses,candidates=len(rows),visited_extra=dict(stats))


def run():
    gate=json.loads((LOG/"navi_decision.json").read_text())
    if gate["passed"]:
        print("Original panel already provides a sufficient lower bound",flush=True)
        return
    todo={o for o,v in gate["counts"].items() if v[0]<8}
    pairs,frames=candidates(todo)
    dump(MAN/"navi_coverage_workload.json",dict(objects=len(todo),frames=len(frames),pairs=sum(map(len,pairs.values()))))
    complete_maps(frames)
    panel=json.loads((MAN/"navi_pair_qc.json").read_text())
    jobs=[]
    for o in sorted(todo):
        subset={k:f for k,f in frames.items() if k.split('/')[0]==o}
        jobs.append((o,pairs[o],subset,[r for r in panel if r['obj']==o and r['bin']==0]))
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(assess_object,jobs))
    n=gate["n_eligible"]+sum(r["passed"] for r in results)
    dump(MAN/"navi_additional_witnesses.json",results)
    dump(LOG/"navi_population_decision.json",dict(n_eligible=n,passed=n>=20,fixed_panel_n=gate["n_eligible"],
        model_scores=0,additional_checked_objects=len(results),object_threshold=20))
    print("Full-source objects with enough small-angle witnesses",n,flush=True)


if __name__=="__main__":
    run()
