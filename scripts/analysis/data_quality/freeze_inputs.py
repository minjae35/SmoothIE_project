"""Build a deterministic negative supplement from the existing RGB and surface points."""
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import cv2
from audit import ASSETS,MANIFEST,WORK,OUT,np,json,zipfile,rgb,arr,file,at,save
from gltf_scene import Scene
from objaverse_sources import DATA

SIDES=WORK/'quality_negatives'
OFFSETS=np.array([-5,-2,2,5])
def descriptor(im,uv):
    x,y=uv.astype(int).T
    blurred=cv2.blur(im,(3,3))
    patch=blurred[(y[:,None,None]+OFFSETS[None,:,None]).clip(0,335),
                  (x[:,None,None]+OFFSETS[None,None,:]).clip(0,335)].astype('f')
    return (patch-patch.mean((1,2),keepdims=True)).reshape(len(x),48)
def squared(a,b):
    norm=lambda x:(x*x).sum(1)
    return np.maximum(norm(a)[:,None]+norm(b)-2*(a@b.T),0)/a.shape[1]
def components():
    parent={r['uid']:r['uid'] for r in ASSETS}
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    textures={}
    for r in ASSETS:
        for key in r['texture_keys']:
            if key in textures:parent[root(r['uid'])]=root(textures[key])
            else:textures[key]=r['uid']
    return {uid:root(uid) for uid in parent}
def build(row):
    uid=row['uid'];diagonal=Scene(DATA/row['path']).diagonal
    with zipfile.ZipFile(file(row)) as z:
        m=json.loads(z.read('meta.json'))
        xy,xyz,off,old=[arr(z,k) for k in ('xy','xyz','offset','neg')]
        rows=[]; extra=[];pairs=[];original_missing=0
        loaded={}
        for i,p in enumerate(m['pairs']):
            a,b=off[i:i+2];n=int(b-a)
            if n<2:
                pairs.append([n,int((old[a:b,0]<0).sum()),0]);continue
            # Bundle views are contiguous. Bound the RGB cache by one object's five views.
            bundle=p['source'].split('_')[0]
            if loaded.get('bundle')!=bundle:loaded={'bundle':bundle}
            for k in (p['source'],p['target']):
                if k not in loaded:loaded[k]=rgb(z,k)
            u,v=xy[a:b,:2],xy[a:b,2:];X=xyz[a:b]
            A=descriptor(loaded[p['source']],u);B=descriptor(loaded[p['target']],v)
            positive=np.sqrt(np.mean((A-B)**2,axis=1))
            target=at(loaded[p['target']],v)
            color=np.max(np.abs(target[:,None]-target),axis=2)
            # Existing negatives require >= .12 channel contrast; supplemental pool is disjoint.
            geometric=(np.max(abs(v[:,None]-v),axis=2)>=28)&(np.sum((X[:,None]-X)**2,axis=2)>=(.1*diagonal)**2)
            noise=np.maximum(positive[:,None],positive[None,:])
            matchable=(squared(B,B)>(2*noise+8)**2)&(squared(A,B)>(positive[:,None]+8)**2)
            valid=geometric&(color<.12*255)&matchable
            rank=np.argsort(np.where(valid,color,1000),axis=1,kind='stable')[:,:min(16,n)]
            add=np.full((n,16),-1,'i2')
            add[:,:rank.shape[1]]=np.where(np.take_along_axis(valid,rank,axis=1),rank,-1)
            enabled=add[:,0]>=0
            rows.append(np.flatnonzero(enabled)+a);extra.append(add[enabled])
            original_missing+=int(((old[a:b,0]<0)&enabled).sum())
            pairs.append([n,int(((old[a:b,0]<0)&~enabled).sum()),int(enabled.sum())])
    ids=np.concatenate(rows).astype('i4') if rows else np.empty(0,'i4')
    values=np.concatenate(extra) if extra else np.empty((0,16),'i2')
    fp=SIDES/(uid+'.npz');tmp=fp.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,rows=ids,indices=values)
    digest=hashlib.sha256(tmp.read_bytes()).hexdigest();tmp.replace(fp)
    return dict(uid=uid,sha256=digest,rows=len(ids),slots=int((values>=0).sum()),newly_available=original_missing,pairs=pairs)

def run():
    comp=components();train={comp[r['uid']] for r in ASSETS if r['split']=='train'}
    dev=[r['uid'] for r in ASSETS if r['split']=='dev' and comp[r['uid']] not in train]
    excluded=[r['uid'] for r in ASSETS if r['split']=='dev' and comp[r['uid']] in train]
    SIDES.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        result=list(pool.map(build,[r for r in ASSETS if r['uid'] not in excluded],chunksize=2))
    save('negative_coverage.json',result)
    policy=dict(version=1,development_uids=dev,excluded_development=excluded,texture_components=comp,
                negative_sha256={r['uid']:r['sha256'] for r in result},supplement='At most 16 additional low-color-contrast, spatially distinctive negatives within the fixed 32 slots; see freeze_inputs.py.')
    dest=MANIFEST/'quality_inputs.json'
    if dest.exists() and json.loads(dest.read_text())!=policy:raise RuntimeError('Recovery differs from frozen policy')
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(policy,indent=1));tmp.replace(dest)
if __name__=='__main__':run()
