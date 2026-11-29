"""Validate the sealed corpus independently of the learning code."""
import concurrent.futures as cf
import hashlib
import io
import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
from common import MANIFEST,OUT,WORK,affine,dump
from render import KBASE
from training_data import PreparedData,make_schedule
cv2.setNumThreads(1)

def check(item):
    row,receipt=item
    uid=row['uid'];p=Path(receipt['path'])
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['sha256']
    def read(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
    with zipfile.ZipFile(p) as z:
        m=json.loads(z.read('meta.json'))
        assert m['uid']==uid and m['asset_sha256']==row['sha256'] and m['split']==row['split']
        mask=np.unpackbits(read(z,'mask'),axis=-1);sensor=np.unpackbits(read(z,'sensor'),axis=-1)
        xy=read(z,'xy');X=read(z,'xyz');neg=read(z,'neg');offs=read(z,'offset');bary=read(z,'bary');ids=read(z,'face')
        assert len(X)==len(ids)==len(xy)==len(neg)==len(bary)==offs[-1] and offs[0]==0 and np.all(np.diff(offs)>=0)
        assert (bary>=-1e-4).all() and (bary.sum(1)<1.0001).all() and (ids>=0).all() and (ids<row['faces']).all()
        assert (mask<=sensor).all() and xy.shape[1]==4 and np.isfinite(X).all()
        views=m['views']
        assert len(views)==(72 if row['split']=='train' else 120)
        assert len(m['pairs'])==(96 if row['split']=='train' else 192)
        occ=[]
        for k,v in views.items():
            np.testing.assert_allclose(affine(v['crop'])@KBASE,v['K'],rtol=1e-6,atol=1e-5)
            im=cv2.imdecode(np.frombuffer(z.read('rgb/'+k+'.png'),np.uint8),cv2.IMREAD_COLOR)
            assert im.shape==(336,336,3)
            occ.append(float(mask[v['mask_index']].mean()))
        residual=0.;ge32=0;zero=0;no_same=0;negs=0;small=0;wide=0;rel_delta={}
        for i,pair in enumerate(m['pairs']):
            a,b=offs[i:i+2];n=int(b-a)
            if pair['delta'] in (5,30): rel_delta.setdefault(pair['delta'],[]).append(n)
            assert n==pair['n'] and n<=256
            if n==0:zero+=1;continue
            ge32+=int(n>=32)
            if pair['delta']==5:small+=n
            if pair['delta']==30:wide+=n
            rr=neg[a:b];assert (rr>=-1).all() and (rr<n).all()
            no_same+=int((rr[:,0]<0).sum());negs+=int((rr>=0).sum())
            for k,uv in [(pair['source'],xy[a:b,:2]),(pair['target'],xy[a:b,2:])]:
                v=views[k];K=np.array(v['K']);cam=(X[a:b]-v['eye'])@np.array(v['R']).T
                projected=cam[:,:2]/cam[:,2,None]*np.diag(K)[:2]+K[:2,2]
                residual=max(residual,float(np.abs(projected-uv).max()))
                pixels=uv.astype(int);assert (pixels>=0).all() and (pixels<336).all()
                assert mask[v['mask_index'],pixels[:,1],pixels[:,0]].all()
        assert residual<.021 and len(offs)==len(m['pairs'])+1 and np.isfinite(residual)
        return dict(uid=uid,split=row['split'],views=len(views),pairs=len(m['pairs']),edges=len(X),empty=zero,pairs_ge32=ge32,
                    small_edges=small,wide_edges=wide,negative_slots=negs,no_same_negative=no_same,bytes=receipt['bytes'],
                    max_projection=residual,mean_fg=float(np.mean(occ)),min_fg=min(occ),empty_views=sum(x==0 for x in occ))

def run():
    assets=json.loads((MANIFEST/'assets.json').read_text())['assets']
    receipts={r['uid']:r for r in json.loads((MANIFEST/'shard_index.json').read_text())}
    assert len(assets)==len(receipts)==len(set(r['key'] for r in assets))==1152
    with cf.ProcessPoolExecutor(12) as pool:
        checked=list(pool.map(check,[(r,receipts[r['uid']]) for r in assets],chunksize=2))
    dump(MANIFEST/'shard_qc.json',checked)
    stats={}
    for sp in ('train','dev'):
        sub=[r for r in checked if r['split']==sp]
        stats[sp]={k:sum(r[k] for r in sub) for k in ['views','pairs','edges','empty','pairs_ge32','small_edges','wide_edges','negative_slots','no_same_negative','bytes','empty_views']}
        stats[sp].update(assets=len(sub),anchor_only_objects=sum(r['edges']==0 for r in sub),mean_foreground=float(np.mean([r['mean_fg'] for r in sub])),max_projection=max(r['max_projection'] for r in sub))
    assert stats['train']['assets']==1024 and stats['dev']['assets']==128
    make_schedule()
    batches=[]
    for seed in range(3):
        ds=PreparedData(seed)
        assert all(len(set(ids))==4 for ids in ds.schedule[:,:,0])
        for step in (0,9999):
            batch=ds[step]; digest=hashlib.sha256(); slots=0
            for i,o in enumerate(batch):
                assert o['rgb'].shape==(3,336,336,3) and len(o['relations'])==4
                digest.update(o['rgb'].tobytes())
                for rel in o['relations']:
                    ref=rel['cross_negative'];indices=ref[:,:,0];assert np.all((indices==-1)|((indices!=i)&(indices>=0)&(indices<4)))
                    digest.update(ref.tobytes());slots+=int((indices>=0).sum())
            batches.append(dict(seed=seed,step=step,cross_negative_slots=slots,sha256=digest.hexdigest()))
    dump(OUT/'training_data_qc.json',dict(splits=stats,verified_shards=len(checked),sample_batches=batches,model_scores=0,updates=0))
    print(stats,flush=True)
if __name__=='__main__':run()
