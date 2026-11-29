"""Deterministic RGB/geometry minibatches shared by all SmoothIE learning arms.

No network or optimizer is constructed. Coordinates use pixel-edge origins with
pixel centers at half integers. Patch sampling uses xy * (2 / 336) - 1 and
align_corners=False. Negative index -1 means missing and must be masked.
"""
from functools import lru_cache
import hashlib
import io
import json
import zipfile
import cv2
import numpy as np
from common import MANIFEST,OUT,WORK,dump,valid_patches
from quality_inputs import component, development_assets, effective_negatives

@lru_cache(maxsize=8)
def geometry(path):
    keys=['xy','xyz','face','bary','neg','offset','mask','sensor']
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('meta.json'))
        data={k:np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False) for k in keys}
    data['neg']=effective_negatives(meta['uid'],data['neg'])
    return meta,data

def bundle(path,bi):
    meta,data=geometry(str(path))
    angles=(0,5,30,2,10) if meta['split']=='dev' else (0,5,30)
    names=[f'b{bi:02d}_d{d:02d}' for d in angles]
    rgb=[]; pads=[]
    with zipfile.ZipFile(path) as z:
        for k in names:
            buf=np.frombuffer(z.read('rgb/'+k+'.png'),np.uint8)
            rgb.append(cv2.cvtColor(cv2.imdecode(buf,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB))
            idx=meta['views'][k]['mask_index']
            pads.append(np.unpackbits(data['sensor'][idx],axis=-1).astype(bool))
    rel=[]
    for i,p in enumerate(meta['pairs']):
        if p['source'] not in names or p['target'] not in names:continue
        a,b=data['offset'][i:i+2]
        rel.append(dict(source=names.index(p['source']),target=names.index(p['target']),delta=p['delta'],
                        **{k:data[k][a:b] for k in ['xy','xyz','face','bary','neg']}))
    sensor=np.stack(pads)
    small_valid=all(len(r['xy'])>0 for r in rel if r['delta']==5)
    return dict(uid=meta['uid'],rgb=np.stack(rgb),sensor_valid=sensor,valid_patches=valid_patches(sensor),smoothness_pair_valid=small_valid,relations=rel)

def make_schedule():
    assets=json.loads((MANIFEST/'assets.json').read_text())['assets']
    train=[r['uid'] for r in assets if r['split']=='train']
    assert len(train)==1024
    records=[]
    for seed in range(3):
        rng=np.random.default_rng(seed)
        # Each block of 256 updates contains every object once. Each object cycles
        # through all 24 bundles before any bundle of that object is repeated.
        ring=np.stack([rng.permutation(24) for _ in train])
        chunks=[]
        for round_id in range(40):
            ids=rng.permutation(len(train))
            ids_and_views=np.column_stack((ids,ring[ids,round_id%24]))
            chunks.append(ids_and_views.reshape(256,4,2))
        schedule=np.concatenate(chunks)[:10000].astype('i2')
        path=MANIFEST/f'train_schedule_seed{seed}.npy';np.save(path,schedule)
        records.append(dict(seed=seed,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    dump(MANIFEST/'train_schedule.json',dict(uids=train,steps=10000,bundles_per_step=4,image_order=[0,5,30],seeds=records,negative_seed_schema='SeedSequence([seed,step,object_slot,relation_slot])'))

class PreparedData:
    def __init__(self,seed):
        self.seed=seed
        info=json.loads((MANIFEST/'train_schedule.json').read_text())
        self.uids=info['uids']
        self.schedule=np.load(info['seeds'][seed]['path'],mmap_mode='r')

    def __getitem__(self,step):
        batch=[bundle(WORK/'renders/train'/(self.uids[i]+'.zip'),bi) for i,bi in self.schedule[step]]
        for i,obj in enumerate(batch):
            for j,rel in enumerate(obj['relations']):
                n=len(rel['xy']);pool=[]
                for other_idx,other in enumerate(batch):
                    if other_idx==i or component(other['uid'])==component(obj['uid']):continue
                    rel2=other['relations'][j]
                    for x,y in rel2['xy'][:,2:]:
                        pool.append((other_idx,rel2['target'],x,y))
                pool=np.array(pool,dtype='f').reshape(-1,4)
                num=min(32,len(pool))
                rng=np.random.default_rng(np.random.SeedSequence([self.seed,step,i,j]))
                refs=np.full((n,32,4),-1,'f')
                if n and num:
                    choices=np.argpartition(rng.random((n,len(pool)),dtype='f'),num-1,axis=1)[:,:num]
                    refs[:,:num]=pool[choices]
                rel['cross_negative']=refs
                # Empty geometry contributes only to the common image anchor. In
                # all arms skip a ranking query if it has no valid negative.
                rel['ranking_valid']=((rel['neg']>=0).any(1)|(refs[:,:,0]>=0).any(1))
        return batch
