"""Independent closest-ray test plus byte-identical replay of a sealed shard."""
import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from common import OUT,WORK,MANIFEST,dump
from objaverse_sources import DATA
from navi_panel import MAN
import render
from gltf_scene import Scene

def first_hit(vertices,triangles,eye,X):
    t0=vertices[triangles[:,0]]; e1=vertices[triangles[:,1]]-t0;e2=vertices[triangles[:,2]]-t0
    ray=X-eye
    cross=np.cross(ray,e2);det=np.sum(cross*e1,axis=1)
    inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-13)
    dist=eye-t0;q=np.cross(dist,e1)
    u=inv*np.sum(dist*cross,axis=1); v=inv*(q@ray); t=inv*np.sum(q*e2,axis=1)
    valid=(np.abs(det)>1e-13)&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)&(t>0)
    if not valid.any():raise ValueError('Ray missed all physical surfaces')
    return float(t[valid].min())

def run():
    ids=[json.loads(x) for x in (MANIFEST/'asset_intake.jsonl').read_text().splitlines() if x]
    cat={r['uid']:r for r in json.loads((MAN/'objaverse_candidates.json').read_text())['rows']}
    picks=[]
    for obj in ids:
        if obj['status']!='accepted' or not 500<obj['faces']<25000:continue
        path=MANIFEST/'shards'/(obj['uid']+'.json')
        if path.exists():
            r=json.loads(path.read_text())
            if r['edges']>=32:picks.append(r)
        if len(picks)==5:break
    if len(picks)!=5:raise RuntimeError('Waiting for five qualifying QA objects')
    rng=np.random.default_rng(413)
    max_error=0.;count=0
    for r in picks:
        s=Scene(DATA/cat[r['uid']]['path']);v=s.v.astype('d')
        with zipfile.ZipFile(r['path']) as z:
            X=np.load(io.BytesIO(z.read('xyz.npy'))).astype('d')
            offsets=np.load(io.BytesIO(z.read('offset.npy')));meta=json.loads(z.read('meta.json'))
        for i in rng.choice(len(X),12,replace=False):
            pair=meta['pairs'][np.searchsorted(offsets,i,side='right')-1]
            for k in ['source','target']:
                eye=np.array(meta['views'][pair[k]]['eye'])
                err=abs(first_hit(v,s.faces,eye,X[i])-1.)*np.linalg.norm(X[i]-eye)
                max_error=max(max_error,err);count+=1
    if max_error>3e-4:raise RuntimeError(f'Ray discrepancy {max_error}')
    r=picks[0]
    # Replay in a private temporary directory. Only this duplicate is discarded.
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        render.RDIR=Path(tmp)/'out';render.MANIFEST=Path(tmp)/'man'
        replay=render.render_asset(dict(cat[r['uid']],split=r['split']))
        equal=replay['sha256']==r['sha256']
    dump(OUT/'geometry_replay.json',dict(objects=[r['uid'] for r in picks],closest_rays=count,max_distance_normalized=max_error,
         replay_uid=r['uid'],original_sha=r['sha256'],replay_sha=replay['sha256'],same_bytes=equal))
    if not equal:raise RuntimeError('Nonidentical shard replay')
if __name__=='__main__':run()
