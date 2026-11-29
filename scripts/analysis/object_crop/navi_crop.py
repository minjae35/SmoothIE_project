import json
import hashlib
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image,ImageOps
from common import WORK,OUT,MANIFEST,N,crop_box,nearest_indices,rgb_crop,affine,budget,dump
from navi_panel import NAV,MAN,members,direction,rt,mk_paths
from scipy.stats import ncf,t
from scipy.optimize import brentq

RAW=WORK/"panel_original"
MAP=WORK/"navi"
def extract(required):
    want={k for rec in required.values() for k in rec["members"].values()}
    inv=json.loads((MAN/"navi_members.json").read_text())
    want={k for k in want if not (RAW/k).exists() or (RAW/k).stat().st_size!=inv[k]}
    budget(sum(inv[k] for k in want)+2**30)
    if want:
        def accept(key,m,data):
            if key in want:
                dst=RAW/key; dst.parent.mkdir(parents=True,exist_ok=True)
                tmp=dst.with_suffix(".part");tmp.write_bytes(data.extractfile(m).read());tmp.replace(dst);want.remove(key)
        members(accept)
    if want: raise ValueError("Missing NAVI members")

def convert(item):
    key,row=item
    frame=row["frame"]; files=row["members"]; h,w=frame["image_size"]
    with Image.open(RAW/files["mask"]) as m:
        mask=np.asarray(m)
        mask=(mask!=0) if mask.ndim==2 else mask.any(axis=2)
    with Image.open(RAW/files["depth"]) as im:
        depth=np.asarray(im)
    if mask.shape!=(h,w) or depth.shape!=mask.shape: raise ValueError(key)
    box=crop_box(mask)
    if not box: return key,dict(empty=True)
    A=affine(box); idx,inside=nearest_indices(box,(h,w))
    foreground=mask[idx]&inside
    dep=depth[idx].copy();dep[~foreground]=0
    dst=MAP/key; dst.parent.mkdir(exist_ok=True,parents=True)
    np.save(str(dst)+".npy",dep)
    with Image.open(RAW/key) as im:
        image=ImageOps.exif_transpose(im)
        if image.size!=(w,h): raise ValueError(key)
        rgb_crop(image.convert("RGB"),box).save(str(dst)+".png",compress_level=2)
    f=frame['camera']['focal_length']
    K=np.array([[f,0,w//2],[0,f,h//2],[0,0,1.]])
    k=A@K
    xyz=np.array([[.21,-.08,1.3],[-.06,.13,2.2],[0,0,1.0]]).T
    def points(P):
        uv=P@xyz
        return uv/uv[2]
    err=np.abs(A@points(K)-points(k)).max()
    return key,dict(box=box,K=k.tolist(),A=A.tolist(),size=[w,h],fg=float(foreground.mean()),pad=float(1-inside.mean()),projection_error_px=float(err))

def get_geometry(key,meta,req):
    m=meta[key]; frame=req[key]['frame']
    if m.get('empty'):
        return np.zeros((N,N)),np.zeros((N,N),bool),np.zeros((N,N),bool),np.array([1,1,0,0]),*rt(frame)
    d=np.load(str(MAP/key)+".npy"); mask=d>0
    z=np.divide(655350.,d,out=np.zeros_like(d,dtype=np.float32),where=mask)
    kernel=np.ones((3,3),np.uint8);jump=cv2.dilate(z,kernel)-cv2.erode(z,kernel)>.03*z
    safe=cv2.distanceTransform((mask&~jump).astype("uint8"),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)>14
    K=np.array(m['K'])
    return z,mask,safe,np.array([K[0,0],K[1,1],K[0,2],K[1,2]]),*rt(frame)

def run():
    req=json.loads((MANIFEST/"navi_required.json").read_text()); extract(req)
    with ThreadPoolExecutor(8) as pool:
        meta=dict(pool.map(convert,req.items()))
    dump(MANIFEST/"navi_frames.json",meta)
    panel=json.loads((MAN/"navi_pair_qc.json").read_text())
    @lru_cache(maxsize=48)
    def get(key):
        return get_geometry(key,meta,req)
    for r in panel:
        a,b=(get(mk_paths(r['scene'],r[x])['rgb']) for x in ['a','b'])
        ab,oa,na=direction(a,b);ba,ob,nb=direction(b,a)
        r['crop']=dict(n_ab=ab,n_ba=ba,eligible=min(ab,ba)>=32,overlap=(oa+ob)/2,source_fg_samples=[na,nb])
    dump(MANIFEST/"navi_pairs.json",panel)
    summarize(panel,meta)

def summarize(panel,meta):
    stats={}
    for method in ['full','crop']:
        rows=[]
        for k in range(3):
            subset=[r for r in panel if r['bin']==k]; objs=sorted({r['obj'] for r in subset})
            rec=lambda r:r if method=='full' else r['crop']
            ns=[min(rec(r)['n_ab'],rec(r)['n_ba']) for r in subset]
            valid=[r for r in subset if rec(r)['eligible']]
            qualified=[o for o in objs if sum(r['obj']==o for r in valid)>=8]
            rows.append(dict(pairs=len(ns),valid=len(valid),objects=len(qualified),qualified=qualified,median_patches=float(np.median(ns)),mean_patches=float(np.mean(ns)),p10_p90=np.quantile(ns,[.1,.9]).tolist(),median_overlap=float(np.median([rec(r)['overlap'] for r in subset])),median_fg=float(np.median([rec(r)['source_fg_samples'][0]/84**2 for r in subset]))))
        stats[method]=rows
    n=stats['crop'][0]['objects']
    power={}
    for size in sorted({20,n}):
        crit=t.ppf(.975,size-1)
        power[size]=brentq(lambda d: ncf.sf(crit**2,1,size-1,size*d*d)-.8,.01,3) if size>=3 else None
    stats.update(passed=n>=20,n_eligible=n,frames=len(meta),max_projection_error=max(x.get('projection_error_px',0) for x in meta.values()),model_scores=0,paired_t_standardized_mde80=power,protocol_sha256=hashlib.sha256((MANIFEST/'protocol.json').read_bytes()).hexdigest())
    dump(OUT/"decision.json",stats)
    print('crop eligible objects',n,flush=True)
if __name__=='__main__':run()
