"""Verify only changed memberships and negatives, plus the normal readers."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
from audit import ASSETS,MANIFEST,WORK,OUT,np,json,zipfile,arr,file,save,summary
from quality_inputs import quality_policy,effective_negatives,development_assets
from training_data import bundle,PreparedData

def check(row):
    uid=row['uid'];path=WORK/'quality_negatives'/(uid+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==quality_policy()['negative_sha256'][uid]
    with zipfile.ZipFile(file(row)) as z:
        old=arr(z,'neg'); off=arr(z,'offset'); xy=arr(z,'xy'); flags=[]
        with np.load(path) as f:ids=f['rows'];extra=f['indices']
        assert np.all(np.diff(ids)>0)
        new=effective_negatives(uid,old)
        assert new.shape==old.shape and ((new>=0).sum(1)>=(old>=0).sum(1)).all()
        for a,b in zip(off[:-1],off[1:]):
            lo,hi=ids.searchsorted([a,b]);pos=ids[lo:hi];e=extra[lo:hi]
            relation=new[a:b]; n=int(b-a)
            flags.append([n,int((relation[:,0]<0).sum())])
            s,k=np.where(e>=0);neighbors=e[s,k]
            if not len(s):continue
            assert (neighbors<n).all() and (neighbors!=pos[s]-a).all()
            assert (np.max(abs(xy[pos[s],2:]-xy[a+neighbors,2:]),axis=1)>=28).all()
            ordered=np.sort(new[pos],axis=1)
            assert np.all((np.diff(ordered)!=0)|(ordered[:,:-1]<0))
        return flags

def run():
    p=quality_policy();dev=development_assets()
    train=[r for r in ASSETS if r['split']=='train']; comp=p['texture_components']
    assert not {comp[r['uid']] for r in train}&{comp[r['uid']] for r in dev}
    with ProcessPoolExecutor(12) as pool:counts=list(pool.map(check,train+dev,chunksize=3))
    c=np.array(counts[:len(train)]).reshape(1024,24,4,2)
    groups=np.array([comp[r['uid']] for r in train]);schedules=[]
    for seed in range(3):
        order=np.load(MANIFEST/f'train_schedule_seed{seed}.npy'); ids=order[:,:,0]
        a=c[ids,order[:,:,1]];n=a[:,:,:,0];missing=a[:,:,:,1]
        valid=groups[ids][:,:,None]!=groups[ids][:,None,:]
        other=np.einsum('tij,tjk->tik',valid,n)
        schedules.append(dict(seed=seed,queries=int(n.sum()),neither=int(missing[other==0].sum()),cross_only=int(missing[other>0].sum()),
               cross_less_32_queries=int(n[other<32].sum()),same_component_slot_pairs=int((~valid).sum()-4*len(ids))))
    for uid in p['excluded_development']:
        try:effective_negatives(uid,np.empty((0,32),dtype='i2'))
        except ValueError:continue
        raise AssertionError('Excluded asset was accessible')
    batch=bundle(file(dev[0]),0);assert batch['rgb'].shape==(5,336,336,3) and len(batch['relations'])==8
    qc={r['uid']:r for r in json.loads((MANIFEST/'shard_qc.json').read_text())}
    q=[qc[r['uid']] for r in dev]
    save('verified_changes.json',dict(shards_checked=len(counts),dev=len(dev),dev_rgb=sum(r['views'] for r in q),
         dev_edges=sum(r['edges'] for r in q),dev_anchor_only=sum(r['edges']==0 for r in q),
         no_component_overlap=True,schedules=schedules))
if __name__=='__main__':run()
