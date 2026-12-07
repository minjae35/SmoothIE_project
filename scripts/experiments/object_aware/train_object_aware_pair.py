"""One matched object-aware training run, using only permitted rows in existing feature caches."""
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import train_instance_aware as ab
from prepare_object_aware_motion import DATA, DEST, OUT
from smooth_representation_data import ROOT, read, sha256
from smooth_representation_pilot import Residual, atomic_pt
from smooth_representation_schedule import build

ARMS = ("control", "candidate")


def pools(rows, role):
    spins=defaultdict(list)
    for i,r in enumerate(rows):
        if r["source"]=="spin" and r["role"]==role:
            spins[r["spin"]].append(i)
    by_cat=defaultdict(lambda:defaultdict(list))
    for indices in spins.values():
        r=rows[indices[0]]
        by_cat[r["category"]][r["group"]].extend(indices)
    choices=[]
    for indices in spins.values():
        r=rows[indices[0]]
        neg=[np.asarray(ids) for group,ids in by_cat[r["category"]].items() if group!=r["group"]]
        az=np.array([rows[i]["az"] for i in indices])
        indices=np.array(indices)
        if neg:
            for i,a in zip(indices,az):
                diff=np.abs(az-a)
                eligible=indices[(np.minimum(diff,72-diff)>=12)&(np.minimum(diff,72-diff)<=24)]
                if len(eligible):
                    choices.append((i,eligible,neg))
    return choices


def sample_tuples(pool, rng, count):
    index=rng.integers(len(pool),size=count*16)
    result=np.empty((len(index),6),int)
    for j,k in enumerate(index):
        a,ps,ns=pool[k]
        ids=rng.choice(len(ns),min(4,len(ns)),replace=False)
        neg=[choices[rng.integers(len(choices))] for n in ids for choices in [ns[n]]]
        result[j]=[a,ps[rng.integers(len(ps))],*neg,*([neg[0]]*(4-len(neg)))]
    return result.reshape(count,16,6)


def fast_quantile(values,weights,keys,level):
    v=values.detach().tolist()
    w=weights.detach().tolist()
    order=sorted(range(len(v)),key=lambda i:(v[i],keys[i]))
    stop=float(weights.detach().sum())
    cum=0.
    for i in order:
        cum+=w[i]
        if cum/stop>=level:break
    return values[i]


def cache(rows, motion, device):
    keep={i for role in ['fit','monitor'] for i in motion[role]['rows']}
    banks={}
    for name,shape in [('tokens',(5,768)),('proposed',(768,))]:
        target=torch.zeros((len(rows),*shape),device=device,dtype=torch.float16 if name=='tokens' else torch.float32)
        for f in sorted(DATA.glob('cache_*/done.json')):
            meta=read(f)
            arr=np.load(f.parent/(name+'.npy'),mmap_mode='r')
            use=np.array([i for i in range(meta['first'],meta['end']) if rows[i]['source']!='co3d' or i in keep])
            target[use]=torch.from_numpy(arr[use-meta['first']]).to(device=device,dtype=target.dtype)
        banks[name]=target
    return banks


def plan(batches, pool, motion, seed):
    rng=np.random.default_rng(seed)
    tuples=sample_tuples(pool,rng,len(batches))
    real=motion['triples']
    indices=np.asarray([r['indices'] for r in real],int).reshape(-1,3)
    degrees=np.asarray([r['degrees'] for r in real],np.float32).reshape(-1,2)
    # Cycling here also covers clean CO3D rows outside the qualified motion triples.
    draws=np.concatenate([rng.permutation(motion['rows']) for _ in range(1+len(batches)*32//len(motion['rows']))])
    plans=[]
    for n,batch in enumerate(batches):
        b=dict(batch)
        b['diversity']=b['diversity'][:96]+draws[32*n:32*n+32].tolist()
        sample=rng.choice(len(real),min(8,len(real)),replace=False)
        plans.append((b,tuples[n],indices[sample],degrees[sample]))
    return plans


def velocity_changes(z,degrees):
    speed=(z[:,1:]-z[:,:-1])/degrees[:,:,None]
    return speed.norm(dim=-1).mean(1), (speed[:,1]-speed[:,0]).norm(dim=-1)


def losses(model,active,plan,banks,groups,caps,tau):
    b,tuples,real,degrees=plan
    geometry,h,div=b['geometry'],b['h'],b['diversity']
    ids=geometry+h+div+tuples.ravel().tolist()+real.ravel().tolist()
    raw=F.normalize(banks['tokens'][ids].float(),dim=-1)
    base=raw[:,0]
    z=model(raw,'cls_patch')
    sizes=[128,len(h),len(div),tuples.size,real.size]
    geo,yh,yd,yi,yr=z.split(sizes)
    xg,xh,xd,xi,xr=base.split(sizes)
    w=z.new_tensor(b['weights'])
    wins=[dict(weight=weight,id=k) for weight,k in zip(b['weights'],b['names'])]
    prop=F.normalize(banks['proposed'][geometry].float())
    terms=ab.batch_terms(geo,prop[:80].reshape(16,5,768).cpu().numpy(),wins)
    far=ab.weighted_mean(1-(xg[:80].reshape(16,5,768)[:,2]*xg[80:96]).sum(-1),w)
    within=ab.weighted_mean(.5*(prop[96::2]-prop[97::2]).square().sum(-1),w)
    _,hinge,_=ab.preservation_loss(yh,xh,None,ab.weighted_mean(terms['d90'],w),ab.weighted_mean(terms['within'],w),far,within)
    mask=groups[div,None]==groups[div][None,:]
    teacher=(xd@xd.T/tau).masked_fill(mask,-1e4)
    logits=(yd@xd.T/tau).masked_fill(mask,-1e4)
    preserve=hinge+F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction='batchmean')+(yd-xd).square().sum(-1).mean()
    def margin(bank):
        bank=bank.reshape(16,6,768)
        sim=(bank[:,:1]*bank[:,1:]).sum(-1)
        return sim[:,0]-sim[:,1:].amax(1)
    identity=F.relu(margin(xi).clamp_min(tau)-margin(yi)).mean()/tau
    abo,_=ab.smoothness(terms,wins,caps['caps'],caps['proposed'])
    real_loss=z.new_zeros(())
    if real.size:
        angles=z.new_tensor(degrees)
        base_terms=velocity_changes(xr.reshape(-1,3,768),angles)
        current=velocity_changes(yr.reshape(-1,3,768),angles)
        real_loss=torch.stack([F.relu(v-factor*t)/t.clamp_min(1e-4) for v,t,factor in zip(current,base_terms,(.95,.90))]).mean()
    smooth=abo+real_loss
    total=preserve+identity+(smooth if active else 0)
    return total,torch.stack([preserve,identity,smooth,abo,real_loss]).detach()


def monitor(model,active,panels,banks,groups,caps,tau):
    with torch.no_grad():
        return {key:torch.stack([losses(model,active,p,banks,groups,caps,tau)[1] for p in plans]).mean(0).tolist() for key,plans in panels.items()}


def main():
    rank=int(os.environ['LOCAL_RANK'])
    dist.init_process_group('gloo')
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    ab.weighted_quantile=fast_quantile
    name=ARMS[rank];active=name=='candidate'
    folder=OUT/name;folder.mkdir(exist_ok=True)
    motion=read(OUT/'motion.json')
    assert motion['manifest']==sha256(DATA/'manifest.json')
    cfg=yaml.safe_load((DATA/'config.lock.yaml').read_text())
    tau=cfg['loss']['cosine_temperature']
    manifest=read(DATA/'manifest.json');rows=manifest['rows']
    source=read(DATA/'schedule.json')
    count=source['sizes']['updates']['epoch_steps']
    bank=cache(rows,motion,device)
    groups=torch.tensor(np.unique([r['group'] for r in rows],return_inverse=True)[1],device=device)
    caps=read(ROOT/cfg['data']['historical_caps'])
    pool={r:pools(rows,r) for r in ('fit','monitor')}
    panels={r:plan(source[r],pool[r],motion[r],8000+i) for i,r in enumerate(pool)}
    head=Residual(cfg).to(device)
    opt=cfg['optimizer']
    optimizer=torch.optim.AdamW(head.parameters(),lr=opt['lr'],weight_decay=opt['weight_decay'])
    initial=monitor(head,active,panels,bank,groups,caps,tau)
    trace=[];best=np.full(2,np.inf);pat=np.zeros(2,int);scale=1.;reduced=0
    ep=1
    while True:
        saved=DEST/f'schedule_{ep:03}.json.gz'
        if saved.exists():
            with gzip.open(saved,'rt') as f:batches=json.load(f)
        else:batches,_=build(manifest,'fit',ep-1,count)
        steps=plan(batches,pool['fit'],motion['fit'],12000+ep)
        start=time.monotonic()
        for j,step in enumerate(steps):
            lr=opt['lr']*scale*min(1,((ep-1)*count+j+1)/(.1*count))
            optimizer.param_groups[0]['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            loss,_=losses(head,active,step,bank,groups,caps,tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),opt['grad_clip'],error_if_nonfinite=True)
            optimizer.step()
        curves=monitor(head,active,panels,bank,groups,caps,tau)
        end=3 if active else 2
        M={r:float(np.mean(np.array(x[:end])/np.maximum(.1,initial[r][:end]))) for r,x in curves.items()}
        report=dict(epoch=ep,M=M,curves=curves,initial=initial,steps=ep*count,lr=lr,gpu_seconds=time.monotonic()-start)
        assert all(np.isfinite(list(M.values())))
        atomic_pt(folder/f'model_{ep:03}.pt',head.state_dict())
        (folder/f'epoch_{ep:03}.json').write_text(json.dumps(report,allow_nan=False))
        both=[None,None];dist.all_gather_object(both,M['monitor'])
        trace.append(both);scores=np.array(both)
        improved=scores<best*.99;best=np.where(improved,scores,best);pat=np.where(improved,0,pat+1)
        if rank==0:print(ep,both,pat,scale,flush=True)
        if min(pat)>=3 and ep>=8:
            if reduced:break
            scale=.3;reduced=ep;pat[:]=0;best=scores.copy()
        ep+=1
    if rank==0:
        t=np.array(trace)
        result=dict(common=int(t.mean(1).argmin()+1),own={name:int(i+1) for name,i in zip(ARMS,t.argmin(0))},
                    epochs=ep,steps_per_arm=ep*count,lr_reduced_after=reduced,reason='both monitor curves plateaued at reduced LR',
                    motion_sha=sha256(OUT/'motion.json'),protocol_sha=sha256(ROOT/'docs/plans/object_aware_pair.md'),
                    script_sha=sha256(Path(__file__)))
        (OUT/'endpoint.json').write_text(json.dumps(result))
    dist.destroy_process_group()

if __name__=='__main__':main()
