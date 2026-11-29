"""Build a preregistered, model-free NAVI panel from the pinned local archive."""
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.transform import Rotation

from resources import CACHE, LOG, MAN, budget

NAV = CACHE/"navi"
ARCHIVE = NAV/"navi_v1.5.tar.gz"
META = NAV/"annotations"
MAPS = NAV/"maps336"
EXCLUDE = "schleich_african_black_rhino"
BINS = ((2,10),(10,30),(30,180.000001))
N = 336
P = 14
cv2.setNumThreads(1)


def dump(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+"\n")
    os.replace(tmp,path)


def members(handler):
    if not (MAN/"navi_archive.json").exists() or not ARCHIVE.is_file():
        raise RuntimeError("Verified archive required")
    with gzip.open(ARCHIVE,"rb") as stream, tarfile.open(fileobj=stream,mode="r|",bufsize=2**20) as data:
        for m in data:
            if not m.isfile():
                continue
            root,sep,key=m.name.partition("/")
            if root!="navi_v1.5" or not sep or ".." in key.split("/"):
                raise ValueError(m.name)
            handler(key,m,data)


def index():
    inventory={}
    def record(key,m,data):
        inventory[key]=m.size
        if key.endswith("/annotations.json") or key.startswith("custom_splits/pairwise_pixel_correspondences/"):
            out=META/key
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_bytes(data.extractfile(m).read())
    members(record)
    dump(MAN/"navi_members.json",inventory)


def mk_paths(scene,filename):
    stem=Path(filename).stem
    return dict(rgb=f"{scene}/images/{filename}",depth=f"{scene}/depth/{stem}.png",mask=f"{scene}/masks/{stem}.png")


def rt(frame):
    q=frame["camera"]["q"]
    return Rotation.from_quat([*q[1:],q[0]]).as_matrix(), np.array(frame["camera"]["t"])


def select():
    inventory=json.loads((MAN/"navi_members.json").read_text())
    keys=defaultdict(list)
    counts=defaultdict(Counter)
    objects=set()
    scenes={}
    official=set()
    for path in META.glob("custom_splits/pairwise_pixel_correspondences/pairs-*.txt"):
        for line in path.read_text().splitlines():
            parts=line.split()
            if len(parts)>=3:
                a,b=(p.removeprefix("./").removeprefix("navi_v1.5/") for p in parts[:2])
                official.add(tuple(sorted((a,b))))
    for path in sorted(META.glob("*/*/annotations.json")):
        scene=str(path.parent.relative_to(META))
        obj=scene.split("/")[0]
        objects.add(obj)
        frames=json.loads(path.read_text())
        counts[obj]["annotation_frames"]+=len(frames)
        if obj==EXCLUDE:
            continue
        poses=[rt(f) for f in frames]
        names=[f["filename"] for f in frames]
        available=[all(k in inventory for k in mk_paths(scene,n).values()) for n in names]
        counts[obj]["frames_with_rgb_depth_mask"]+=sum(available)
        scenes[scene]={f["filename"]:f for f in frames}
        centers=np.array([-r.T@t for r,t in poses])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        angles=np.rad2deg(np.arccos(np.clip(centers@centers.T,-1,1)))
        ixs=np.triu_indices(len(frames),1)
        for i,j in zip(*ixs):
            ang=float(angles[i,j])
            which=next((k for k,(lo,hi) in enumerate(BINS) if lo<=ang<hi),None)
            if which is None or not available[i] or not available[j] or names[i]==names[j]:
                continue
            counts[obj][f"angle_bin_{which}"]+=1
            a,b=sorted((names[i],names[j]))
            rank=hashlib.sha256(f"{scene}/{a}|{scene}/{b}".encode()).hexdigest()
            # Take the smallest 16 hashes per stratum, merging per-scene lists.
            keys[obj,which].append((rank,scene,a,b,ang))
        for k in range(3):
            keys[obj,k]=sorted(keys[obj,k])[:16]
    panel=[]
    required={}
    for (obj,k),rows in sorted(keys.items()):
        for rank,scene,a,b,ang in rows:
            fa,fb=scenes[scene][a],scenes[scene][b]
            ra,_=rt(fa); rb,_=rt(fb)
            rot=float(np.degrees(np.arccos(np.clip((np.trace(ra@rb.T)-1)/2,-1,1))))
            rgb=[mk_paths(scene,n)["rgb"] for n in (a,b)]
            panel.append(dict(id=rank,obj=obj,scene=scene,a=a,b=b,angle=ang,so3=rot,bin=k,
                              official_pair=tuple(sorted(rgb)) in official,
                              unoccluded=all(f.get("occluded") is False for f in (fa,fb))))
            for f in (fa,fb):
                paths=mk_paths(scene,f["filename"])
                required[paths["rgb"]]={"frame":f,"members":paths}
    dump(MAN/"navi_panel.json",panel)
    dump(MAN/"navi_inventory_summary.json",dict(objects=sorted(objects),counts=counts,official_pairs=len(official)))
    dump(NAV/"required.json",required)
    print("panel",len(panel),"unique frames",len(required),flush=True)


def map_path(rgb,kind):
    return MAPS/(rgb+"."+kind+".npy")


def scale_info(f):
    h,w=f["image_size"]
    r=N/max(h,w)
    height,width=round(h*r),round(w*r)
    return width,height,(N-width)//2,(N-height)//2


def convert(item,raw):
    kind,rgb,frame=item
    w,h,x,y=scale_info(frame)
    with Image.open(io.BytesIO(raw)) as im:
        iw,ih=im.size
        if kind=="rgb":
            exif=im.getexif().get(274,1)
            if exif in (5,6,7,8):
                iw,ih=ih,iw
            # JPEG thumbnail decode validates image entropy data with reduced decode cost.
            im.draft("RGB",(336,336))
            im.load()
            if (ih,iw)!=tuple(frame["image_size"]):
                raise ValueError(f"RGB geometry mismatch {rgb} {(ih,iw)} {frame['image_size']}")
            return
        oh,ow=frame["image_size"]
        if abs(iw/ih-ow/oh)>0.005:
            raise ValueError(f"GT geometry mismatch {rgb} {(ih,iw)}")
        if kind=="depth" and im.mode not in ("I","I;16","I;16B"):
            raise ValueError(f"Unexpected depth mode {im.mode}")
        small=np.asarray(im.resize((w,h),Image.Resampling.NEAREST))
        if small.ndim==3:
            small=small.any(axis=2)
        dtype=np.uint16 if kind=="depth" else np.bool_
        result=np.zeros((N,N),dtype=dtype)
        result[y:y+h,x:x+w]=small.astype(dtype)
        out=map_path(rgb,kind)
        out.parent.mkdir(exist_ok=True,parents=True)
        np.save(out,result)


def stage_maps():
    required=json.loads((NAV/"required.json").read_text())
    pending={}
    for rgb,row in required.items():
        for kind,key in row["members"].items():
            pending[key]=(kind,rgb,row["frame"])
    tasks=set()
    failures=[]
    budget(len(required)*N*N*3)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        def finish(futures):
            for f in futures:
                try:
                    f.result()
                except Exception as e:
                    failures.append(str(e))
        def handle(key,m,data):
            if key not in pending:
                return
            if len(tasks)>=12:
                done,rest=concurrent.futures.wait(tasks,return_when=concurrent.futures.FIRST_COMPLETED)
                tasks.difference_update(done)
                finish(done)
            item=pending.pop(key)
            tasks.add(pool.submit(convert,item,data.extractfile(m).read()))
        members(handle)
        finish(tasks)
    dump(LOG/"navi_map_qc.json",dict(failures=failures,missing=sorted(pending),frames=len(required)))
    if failures or pending:
        raise RuntimeError(f"Metadata/decoding problem: {failures[:4]} missing={len(pending)}")


def frame_data(scene,frame):
    rgb=mk_paths(scene,frame["filename"])["rgb"]
    disparity=np.load(map_path(rgb,"depth"))
    mask=np.load(map_path(rgb,"mask")) & (disparity>0)
    z=np.divide(655350.,disparity,out=np.zeros_like(disparity,dtype=np.float32),where=mask)
    kernel=np.ones((3,3),np.uint8)
    jump=cv2.dilate(z,kernel)-cv2.erode(z,kernel)>0.03*z
    safe=cv2.distanceTransform((mask & ~jump).astype("uint8"),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)>14
    h,w=frame["image_size"]
    width,height,x,y=scale_info(frame)
    focal=frame["camera"]["focal_length"]
    intr=np.array([focal*width/w,focal*height/h,x+(w//2)*width/w,y+(h//2)*height/h])
    return (z,mask,safe,intr,*rt(frame))


def direction(src,tgt):
    z,mask,safe,k,r,t=src
    z2,mask2,safe2,k2,r2,t2=tgt
    yy,xx=np.mgrid[2:N:4,2:N:4]
    pick=mask[yy,xx]
    x,y=xx[pick],yy[pick]
    if not len(x):
        return 0,0.,0
    uv=np.column_stack((x+.5,y+.5))
    def unproject(points,depth,intr):
        return np.column_stack(((points-intr[2:])/intr[:2],np.ones(len(depth))))*depth[:,None]
    def project(points,intr):
        return points[:,:2]/np.maximum(points[:,2:],1e-8)*intr[:2]+intr[2:]
    pts=unproject(uv,z[y,x],k)
    target=((pts-t)@r)@r2.T+t2
    v=project(target,k2)
    valid=(target[:,2]>0)&((v>=0)&(v<N)).all(axis=1)
    ix,iy=np.floor(v).astype(np.int64).clip(0,N-1).T
    observed=z2[iy,ix]
    valid &= mask2[iy,ix] & (np.abs(target[:,2]-observed)<=.01*np.maximum(observed,1e-8))
    pts2=unproject(np.column_stack((ix+.5,iy+.5)),observed,k2)
    back=((pts2-t2)@r2)@r.T+t
    valid &= (back[:,2]>0)&(np.linalg.norm(project(back,k)-uv,axis=1)<=1.5)
    overlap=float(valid.mean())
    valid &= safe[y,x]&safe2[iy,ix]
    # Each accepted point must occupy a distinct patch on both images.
    source_ids=(y//P)*(N//P)+x//P
    target_ids=(iy//P)*(N//P)+ix//P
    ia,ib=source_ids[valid],target_ids[valid]
    graph=csr_matrix((np.ones(len(ia),np.int32),(ia,ib)),shape=((N//P)**2,(N//P)**2))
    matches=maximum_bipartite_matching(graph,perm_type="column")
    return int((matches>=0).sum()),overlap,len(x)


def assess():
    from functools import lru_cache
    qc=json.loads((LOG/"navi_map_qc.json").read_text())
    assert not qc["failures"] and not qc["missing"]
    panel=json.loads((MAN/"navi_panel.json").read_text())
    req=json.loads((NAV/"required.json").read_text())
    @lru_cache(maxsize=48)
    def get(scene,name):
        return frame_data(scene,req[mk_paths(scene,name)["rgb"]]["frame"])
    totals=defaultdict(lambda:[0,0,0])
    for row in panel:
        a,b=(get(row["scene"],row[k]) for k in ("a","b"))
        ab,oa,na=direction(a,b);ba,ob,nb=direction(b,a)
        row.update(n_ab=ab,n_ba=ba,overlap=(oa+ob)/2,source_fg_samples=[na,nb])
        row["eligible"]=min(ab,ba)>=32
        totals[row["obj"]][row["bin"]]+=int(row["eligible"])
    inv=json.loads((MAN/"navi_inventory_summary.json").read_text())
    by_obj={o:totals[o] for o in inv["objects"] if o!=EXCLUDE}
    eligible=[o for o,counts in by_obj.items() if counts[0]>=8]
    dump(MAN/"navi_pair_qc.json",panel)
    dump(LOG/"navi_decision.json",dict(passed=len(eligible)>=20,eligible_objects=eligible,counts=by_obj,
         n_eligible=len(eligible),candidate_objects=len(by_obj),technical_only=EXCLUDE,model_scores=0,
         unoccluded_only_objects=sum(sum(r["obj"]==o and r["bin"]==0 and r["eligible"] and r["unoccluded"] for r in panel)>=8 for o in by_obj),
         pairs=len(panel),by_bin=[dict(total=sum(r['bin']==i for r in panel),valid=sum(r['bin']==i and r['eligible'] for r in panel)) for i in range(3)]))
    print("objects passing",len(eligible),"/",len(by_obj),flush=True)


if __name__=="__main__":
    for stage in sys.argv[1:]:
        print("start",stage,flush=True)
        {"index":index,"select":select,"maps":stage_maps,"assess":assess}[stage]()
        print("done",stage,flush=True)
