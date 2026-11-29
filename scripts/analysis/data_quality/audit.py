"""Read existing shards for supervision/appearance statistics; no renderer or model."""
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/analysis/object_crop'))
from common import MANIFEST, WORK
from evaluation_inputs import NaviPairs

OUT = ROOT / 'outputs/smoothie_analysis/data_quality'
SEED = 20261127
ASSETS = json.loads((MANIFEST/'assets.json').read_text())['assets']
cv2.setNumThreads(1)

def save(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=1,allow_nan=False))

def summary(values):
    a = np.asarray(values)
    return [round(float(x), 4) for x in np.percentile(a,[0,10,50,90,100])] if len(a) else []

def rgb(z,k):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read('rgb/'+k+'.png'),np.uint8),1),cv2.COLOR_BGR2RGB)

def arr(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)

def file(r):
    return WORK/'renders'/r['split']/(r['uid']+'.zip')

def at(im,pts):
    x,y = pts.astype(int).T
    return im[y,x].astype('i2')

def appearance(im, target, xy,neg=None):
    """Point RGB absolute differences on a common 0..255 scale. Not a model score."""
    if not len(xy): return []
    src=at(im,xy[:,:2]); pos=at(target,xy[:,2:])
    d=np.max(np.abs(src-pos),axis=1)
    tab=[len(d),float(d.sum()),int((d<=16).sum()),0,0.,0]
    if neg is not None:
        ok=neg[:,0]>=0
        other=pos[neg[ok,0]]
        n=np.max(np.abs(src[ok]-other),axis=1)
        tab[3:]=[int(ok.sum()),float(n.sum()),int((n>d[ok]).sum())]
    return tab

def scan(row):
    with zipfile.ZipFile(file(row)) as z:
        meta=json.loads(z.read('meta.json')); off=arr(z,'offset')
        xy,face,neg= [arr(z,k) for k in ['xy','face','neg']]
        mask=np.unpackbits(arr(z,'mask'),axis=-1)
        names=list(meta['views'])
        footprints=[]; thumbs=[]; signals=[]
        for i in (0,8,17):
            key=f'b{i:02d}_d00'; v=meta['views'][key];im=rgb(z,key)
            m=mask[v['mask_index']].astype(bool); fg=im[m]
            footprints.append(float(m.mean()))
            # Centered colors remove the constant background from similarity screening.
            bg=np.array(meta['backgrounds'][v['bg']],dtype='f')
            masked=(im-bg)*m[:,:,None]/255
            thumbs.append(np.dstack((cv2.resize(masked,(20,20),interpolation=cv2.INTER_AREA),
                               cv2.resize(m.astype('f'),(20,20),interpolation=cv2.INTER_AREA))))
            if len(fg):
                signals.append([float(np.mean(fg.std(0))),float(np.mean(np.max(abs(fg-bg),axis=1)<10)),
                                float(np.mean((fg.max(1)<=5)|(fg.min(1)>=250)))])
        counts=[];byel=Counter(); byaz=Counter(); pos={}
        for j,p in enumerate(meta['pairs']):
            a,b=off[j:j+2];n=int(b-a)
            none=int((neg[a:b,0]<0).sum())
            counts.append([n,int(p['source_candidates']),none])
            if p['delta']==5:
                v=meta['views'][p['source']]
                byel[v['el']]+=n;byaz[int(p['source'][1:3])%12]+=n
            if p['source']=='b08_d00' and p['delta'] in (5,30):
                pos[p['delta']]=appearance(rgb(z,p['source']),rgb(z,p['target']),xy[a:b],neg[a:b])
        seen=np.bincount(face,minlength=row['faces']); k=max(1,int(np.ceil(.01*row['faces'])))
        return dict(uid=row['uid'],counts=counts,fg=footprints,signals=signals,
                    pos=pos,el=byel,az=byaz,seen_faces=int(np.count_nonzero(seen)),
                    top_one_pct_faces=int(np.sort(seen)[-k:].sum())), np.stack(thumbs)

def schedule_stats(train, objects):
    c=np.array([r['counts'] for r in objects],dtype=int).reshape(1024,24,4,3)
    result=[]
    for seed in range(3):
        order=np.load(MANIFEST/f'train_schedule_seed{seed}.npy')
        scheduled=c[order[:,:,0],order[:,:,1]]; n=scheduled[:,:,:,0]; same_missing=scheduled[:,:,:,2]
        others=n.sum(1,keepdims=True)-n
        result.append(dict(seed=seed,queries=int(n.sum()),cross_less_32_queries=int(n[others<32].sum()),
                           no_cross_queries=int(n[others==0].sum()),neither=int(same_missing[others==0].sum()),
                           cross_only=int(same_missing[others>0].sum()),
                           small_valid_bundles=int((n[:,:,:2].min(2)>0).sum())))
    return result

def main():
    with ProcessPoolExecutor(12) as pool: items=list(pool.map(scan,ASSETS,chunksize=6))
    objs,thumbs=zip(*items); train=ASSETS[:1024]; dev=ASSETS[1024:]
    ordered=np.array(thumbs).reshape(len(ASSETS),-1)
    dist=cdist(ordered[1024:],ordered[:1024],'sqeuclidean')/ordered.shape[1]
    dev_near=[(ASSETS[1024+i]['uid'],train[dist[i].argmin()]['uid'],float(np.sqrt(dist[i].min()))) for i in range(len(dev))]
    save('object_statistics.json',objs)
    q=json.loads((MANIFEST/'shard_qc.json').read_text());q={r['uid']:r for r in q}
    T=objs[:1024]; edges=np.array([q[r['uid']]['edges'] for r in T])
    empty=edges==0
    def strata(ids):
        sub=[T[i] for i in ids]
        c=[np.array(r['counts']) for r in sub]
        return dict(objects=len(sub),fg_mean_per_object=summary([q[r['uid']]['mean_fg'] for r in sub]),faces=summary([train[i]['faces'] for i in ids]),
                    candidates=sum(int(a[:,1].sum()) for a in c),zero_source_objects=sum(int(not a[:,1].any()) for a in c),
                    zero_source_directions=sum(int((a[:,1]==0).sum()) for a in c),positive=sum(int(a[:,0].sum()) for a in c),
                    seen_face_fraction=summary([r['seen_faces']/train[i]['faces'] for i,r in zip(ids,sub)]))
    def sum_pos(rows,delta):
        a=[r['pos'][delta] for r in rows if r['pos'][delta]]
        return np.sum(a,axis=0).tolist()
    def overlap(k):
        left={r[k] for r in train};right={r[k] for r in dev}
        return len(left&right)
    tex=defaultdict(set)
    for r in train:
        for key in r['texture_keys']:tex[key].add(r['uid'])
    texture_overlaps={r['uid']:sorted(set().union(*(tex[k] for k in r['texture_keys']))) for r in dev}
    texture_overlaps={k:v for k,v in texture_overlaps.items() if v}
    img=np.array([x for r in T for x in r['signals']]); el=Counter();az=Counter()
    for r in T:el.update(r['el']);az.update(r['az'])
    navi=NaviPairs()
    rng=np.random.default_rng(SEED)
    raw=rng.choice([i for i,r in enumerate(navi.items) if r['bin']==0 and r['crop']['eligible']],48,replace=False)
    nav=[]
    for i in raw:
        r=navi[int(i)];a,b=r['views']
        nav.append(dict(index=int(i),id=r['id'],obj=r['object_id'],photometric=appearance(a['rgb'],b['rgb'],r['forward'])))
    save('navi_sample.json',nav)
    save('review_statistics.json',dict(seed=SEED,train_edges=summary(edges),top_decile_edge_share=np.sort(edges)[-103:].sum()/edges.sum(),
         zero=strata(np.flatnonzero(empty)),nonempty=strata(np.flatnonzero(~empty)),
         top_face_share=sum(r['top_one_pct_faces'] for r in T)/int(edges.sum()),
         elevation_edges=el,azimuth_edges=az,appearance_views=len(img),
         mean_channel_sd=summary(img[:,0]),low_contrast_view_count=int((img[:,0]<5).sum()),
         nearly_background_fraction=summary(img[:,1]),black_white_fraction=summary(img[:,2]),
         obj_photometry={d:sum_pos(T,d) for d in (5,30)},navi_photometry=np.sum([r['photometric'] for r in nav],axis=0).tolist(),
         schedules=schedule_stats(train,T),overlaps={k:overlap(k) for k in ['uid','key','sha256','creator_uid']},
         textures=texture_overlaps,shared_texture_hashes=len(set(tex)&{k for r in dev for k in r['texture_keys']} - {k for k,v in tex.items() if not v}),
         nearest=sorted(dev_near,key=lambda x:x[-1])[:12],textured=sum(bool(r['texture_keys']) for r in train)))
if __name__=='__main__':main()
