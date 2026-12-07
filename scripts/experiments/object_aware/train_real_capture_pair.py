"""Use the existing object-aware losses with a real-capture-majority sampler."""
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from prepare_real_capture_subset import OUT, PREVIOUS
import train_object_aware_pair as base
from smooth_representation_data import ROOT, read, sha256

PROTOCOL=ROOT/'docs/plans/real_capture_data.md'


class Draws:
    def __init__(self, rows, loris, role, motion):
        self.abo=base.pools(rows,role)
        self.co=motion[role]['rows']
        triples=motion[role]['triples']
        self.real=np.array([v['indices'] for v in triples])
        self.degrees=np.array([v['degrees'] for v in triples],np.float32)
        contexts=defaultdict(lambda: defaultdict(list))
        objrows=defaultdict(list)
        for j,r in enumerate(loris):
            if r['role']!=role:continue
            i=j+len(rows)
            contexts[(r['category'],r['factor'],r['segment'])][r['object']].append(i)
            objrows[r['object']].append(i)
        self.loris=np.array([i for v in objrows.values() for i in v])
        self.groups=list(objrows.values())
        co_groups=defaultdict(list)
        for i in self.co:co_groups[rows[i]['group']].append(i)
        self.groups+=list(co_groups.values())
        self.eligible={}
        for obj,ids in objrows.items():
            choices=[]
            for (cls,factor,seg),objects in contexts.items():
                if obj not in objects or len(objects)<2: continue
                anchors=[i for i in ids if loris[i-len(rows)]['factor']!=factor and loris[i-len(rows)]['segment']!=seg]
                if anchors:
                    choices.append((anchors,objects[obj],[v for k,v in objects.items() if k!=obj]))
            if choices:self.eligible[obj]=choices
        self.sources=list(self.eligible.values())
        assert self.sources and len(self.real)>=24

    def plans(self,batches,seed):
        rng=np.random.default_rng(seed)
        n=len(batches)
        # Cycle the diversity streams once before repeating any row.
        def cycle(pool,k):
            return np.concatenate([rng.permutation(pool) for _ in range(1+n*k//len(pool))])[:n*k].reshape(n,k)
        lr=cycle(self.loris,64);co=cycle(self.co,32)
        abo=base.sample_tuples(self.abo,rng,(n+3)//4).reshape(-1,6)[:n*4].reshape(n,4,6)
        choices=cycle(np.arange(len(self.sources)),12)
        for step,original in enumerate(batches):
            b=dict(original)
            b['diversity']=b['diversity'][:16]+b['diversity'][64:80]+lr[step].tolist()+co[step].tolist()
            h=len(b['h']);nr=min(3*h//4,len(self.groups))
            b['h']=b['h'][:h-nr]+[g[rng.integers(len(g))] for j in rng.choice(len(self.groups),nr,replace=False) for g in [self.groups[j]]]
            tuples=[]
            for index in choices[step]:
                contexts=self.sources[index]
                a,p,groups=contexts[rng.integers(len(contexts))]
                neg=[v[rng.integers(len(v))] for j in rng.choice(len(groups),min(4,len(groups)),replace=False) for v in [groups[j]]]
                tuples.append([a[rng.integers(len(a))],p[rng.integers(len(p))],*neg,*([neg[0]]*(4-len(neg)))])
            sample=rng.choice(len(self.real),24,replace=False)
            yield (b,np.concatenate([tuples,abo[step]]),self.real[sample],self.degrees[sample])


def main():
    rank=int(os.environ['LOCAL_RANK']); name=base.ARMS[rank];active=name=='candidate'
    dist.init_process_group('gloo')
    device=torch.device('cuda',rank);torch.cuda.set_device(device)
    torch.manual_seed(0);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    base.ab.weighted_quantile=base.fast_quantile
    protocol_sha=sha256(PROTOCOL)
    folder=OUT/name;folder.mkdir(exist_ok=True)
    if (folder/'epoch_001.json').exists():raise FileExistsError('Existing training records in '+str(folder))
    cfg=yaml.safe_load((base.DATA/'config.lock.yaml').read_text())
    motion=read(PREVIOUS/'motion.json');assert motion['manifest']==sha256(base.DATA/'manifest.json')
    rows=read(base.DATA/'manifest.json')['rows'];loris=read(OUT/'loris.json')['rows']
    bank=base.cache(rows,motion,device)
    tokens=np.load(OUT/'loris_tokens.npy')
    assert tokens.shape==(len(loris),5,768)
    bank['tokens']=torch.cat([bank['tokens'],torch.from_numpy(tokens).to(device)])
    # The Proposed targets are needed only at the original ABO geometry indices.
    groups=torch.tensor(np.unique([r['group'] for r in rows]+['loris:'+r['object'] for r in loris],return_inverse=True)[1],device=device)
    pools={r:Draws(rows,loris,r,motion) for r in ['fit','monitor']}
    source=read(base.DATA/'schedule.json')
    count=source['sizes']['updates']['epoch_steps'];tau=cfg['loss']['cosine_temperature']
    panels={r:list(p.plans(source[r],8000+i)) for i,(r,p) in enumerate(pools.items())}
    caps=read(ROOT/cfg['data']['historical_caps'])
    head=base.Residual(cfg).to(device);opt=cfg['optimizer']
    optimizer=torch.optim.AdamW(head.parameters(),lr=opt['lr'],weight_decay=opt['weight_decay'])
    args=(bank,groups,caps,tau)
    initial=base.monitor(head,active,panels,*args)
    trace=[];best=np.full(2,np.inf);pat=np.zeros(2,int);scale=1.;reduced=0;epoch=0
    while True:
        epoch+=1
        saved=base.DEST/f'schedule_{epoch:03}.json.gz'
        if saved.exists():
            with gzip.open(saved,'rt') as f:batches=json.load(f)
        else:batches,_=base.build(read(base.DATA/'manifest.json'),'fit',epoch-1,count)
        start=time.monotonic()
        for j,step in enumerate(pools['fit'].plans(batches,12000+epoch)):
            lr=opt['lr']*scale*min(1,((epoch-1)*count+j+1)/(.1*count))
            optimizer.param_groups[0]['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            loss,_=base.losses(head,active,step,*args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),opt['grad_clip'],error_if_nonfinite=True)
            optimizer.step()
        curves=base.monitor(head,active,panels,*args)
        end=3 if active else 2
        M={r:float(np.mean(np.array(x[:end])/np.maximum(.1,initial[r][:end]))) for r,x in curves.items()}
        assert all(np.isfinite(list(M.values())))
        report=dict(epoch=epoch,M=M,curves=curves,initial=initial,steps=epoch*count,lr=lr,seconds=time.monotonic()-start)
        base.atomic_pt(folder/f'model_{epoch:03}.pt',head.state_dict())
        (folder/f'epoch_{epoch:03}.json').write_text(json.dumps(report,allow_nan=False))
        both=[None,None];dist.all_gather_object(both,M['monitor'])
        trace.append(both);scores=np.array(both)
        improved=scores<best*.99;best=np.where(improved,scores,best);pat=np.where(improved,0,pat+1)
        if not rank:print(epoch,both,pat,scale,flush=True)
        if min(pat)>=3 and epoch>=8:
            if reduced:break
            scale=.3;reduced=epoch;pat[:]=0;best=scores.copy()
    if rank==0:
        t=np.array(trace)
        result=dict(common=int(t.mean(1).argmin()+1),own={n:int(i+1) for n,i in zip(base.ARMS,t.argmin(0))},
                    epochs=epoch,steps_per_arm=epoch*count,lr_reduced_after=reduced,trace=trace,protocol_sha=protocol_sha,
                    data_sha=sha256(OUT/'loris.json'),tokens_sha=sha256(OUT/'loris_tokens.npy'),motion_sha=sha256(PREVIOUS/'motion.json'),
                    sources={s:sha256(ROOT/'scripts/experiments/object_aware'/s) for s in ['train_object_aware_pair.py','train_real_capture_pair.py','prepare_real_capture_subset.py']})
        (OUT/'endpoint.json').write_text(json.dumps(result))
    dist.destroy_process_group()

if __name__=='__main__':main()
