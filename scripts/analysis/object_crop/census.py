"""Paired census over all same-scene small-angle candidates, no RGB features."""
import json
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from common import MANIFEST,WORK,OUT,crop_box,affine,nearest_indices,budget,dump
from navi_panel import NAV,MAN,EXCLUDE,mk_paths,members,frame_data,direction
from navi_crop import MAP,get_geometry
from navi_coverage import candidates

def stage(frames,meta):
    base=WORK/"geometry_original"
    missing={k:f for k,f in frames.items() if k not in meta}
    need=set()
    for key,f in missing.items():
        p=mk_paths(key.split('/images/')[0],f['filename'])
        need.update((p['depth'],p['mask']))
    sizes=json.loads((MAN/'navi_members.json').read_text())
    wanted={k for k in need if not (base/k).exists() or (base/k).stat().st_size!=sizes[k]}
    budget(sum(sizes[k] for k in wanted)+len(missing)*336*336*2)
    def read(key,m,t):
        if key in wanted:
            dst=base/key;dst.parent.mkdir(exist_ok=True,parents=True);dst.write_bytes(t.extractfile(m).read());wanted.remove(key)
    if wanted:members(read)
    if wanted:raise RuntimeError("Census member missing")
    def make(item):
        key,f=item;p=mk_paths(key.split('/images/')[0],f['filename'])
        with Image.open(base/p['mask']) as im:
            mask=np.asarray(im);mask=mask!=0 if mask.ndim==2 else mask.any(2)
        with Image.open(base/p['depth']) as im: d=np.asarray(im)
        h,w=f['image_size']
        if mask.shape!=(h,w) or d.shape!=(h,w):raise ValueError(key)
        b=crop_box(mask)
        if b is None:return key,dict(empty=True)
        idx,ok=nearest_indices(b,(h,w));z=d[idx].copy();z[~(ok&mask[idx])]=0
        dst=MAP/key;dst.parent.mkdir(exist_ok=True,parents=True);np.save(str(dst)+'.npy',z)
        fl=f['camera']['focal_length'];K=affine(b)@np.array([[fl,0,w//2],[0,fl,h//2],[0,0,1.]])
        return key,dict(box=b,K=K.tolist())
    with ThreadPoolExecutor(6) as pool:meta.update(pool.map(make,missing.items()))
    dump(MANIFEST/'navi_census_frames.json',{k:meta[k] for k in frames})

def object_result(job):
    o,p,frames,meta=job
    req={k:{'frame':f} for k,f in frames.items()}
    @lru_cache(maxsize=140)
    def geom(scene,name,mode):
        key=mk_paths(scene,name)['rgb']
        return frame_data(scene,frames[key]) if mode=='full' else get_geometry(key,meta,req)
    out=[]
    for rank,scene,a,b,ang in sorted(p,key=lambda x:(x[1],x[2],x[3])):
        row=[rank,o]
        for mode in ('full','crop'):
            ga,gb=geom(scene,a,mode),geom(scene,b,mode)
            ab=direction(ga,gb)[0];ba=direction(gb,ga)[0]
            row+= [ab,ba]
        out.append(row)
    return out

def run():
    objs=set(json.loads((MAN/'navi_inventory_summary.json').read_text())['objects'])-{EXCLUDE}
    pairs,frames=candidates(objs)
    meta=json.loads((MANIFEST/'navi_frames.json').read_text())
    stage(frames,meta)
    jobs=[]
    for o in sorted(objs):
        sub={k:f for k,f in frames.items() if k.split('/')[0]==o}
        jobs.append((o,pairs[o],sub,{k:meta[k] for k in sub}))
    rows=[]
    with ProcessPoolExecutor(8) as pool:
        for result in pool.map(object_result,jobs):rows.extend(result)
    import gzip
    with gzip.open(MANIFEST/'navi_census_pairs.jsonl.gz','wt') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    result={}
    locked=json.loads((MANIFEST/'navi_pairs.json').read_text())
    expected={r['id']:[r['n_ab'],r['n_ba'],r['crop']['n_ab'],r['crop']['n_ba']] for r in locked if r['bin']==0}
    assert sum(r[0] in expected for r in rows)==len(expected) and all(r[2:]==expected[r[0]] for r in rows if r[0] in expected)
    for i,name in [(2,'full'),(4,'crop')]:
        ns=[min(r[i:i+2]) for r in rows]
        counts={o:sum(min(r[i:i+2])>=32 for r in rows if r[1]==o) for o in objs}
        result[name]=dict(objects=sum(v>=8 for v in counts.values()),eligible_pairs=sum(counts.values()),patch_median=float(np.median(ns)),patch_mean=float(np.mean(ns)),by_object=counts)
    dump(OUT/'census.json',dict(total_pairs=len(rows),same_panel_matched=len(expected),results=result))
if __name__=='__main__':run()
