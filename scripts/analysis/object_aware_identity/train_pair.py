"""Compare object-aware InfoNCE with and without A+B on the final unit representation."""
from collections import defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from time import monotonic
_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_ROOT / 'src'), str(_ROOT / 'scripts'), str(_ROOT / 'scripts/experiments/object_aware'), str(_ROOT / 'scripts/analysis'), str(_ROOT / 'scripts/analysis/factorized_cross_reconstruction')]

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
import train_instance_aware as ab
from train_object_aware_pair import fast_quantile
from fit import Factorized, load_fit_bank, DATA, MAIN, AN, read, write, digest
from inputs import DEST, MOTION, SOURCE


def schedule(data,rows):
    rng=np.random.default_rng(0)
    natural=data['natural']; synth=data['synthetic']
    by_style=defaultdict(lambda:defaultdict(list))
    for j,(_,_,style,donor,group) in enumerate(synth):
        by_style[style,donor][group].append(j)
    with gzip.open(SOURCE,'rt') as f:
        geometry=json.load(f)[:1000]
    co=read(MOTION)['fit']['rows']
    extras=rng.choice(co,(1000,32))
    plans=[]
    for t,b in enumerate(geometry):
        used=set(); positive=[]
        for style in range(4):
            pool=by_style[style,int(rng.integers(24))]
            chosen=rng.choice([g for g in pool if g not in used],8,replace=False)
            for group in chosen:
                j=int(rng.choice(pool[group])); positive.append([synth[j][0],len(rows)+j]); used.add(group)
        for group in rng.choice([g for g in natural if g not in used],32,replace=False):
            spins=natural[group]; views,catalog=spins[rng.integers(len(spins))]
            positive.append([int(rng.choice(views)),int(rng.choice(catalog))]); used.add(group)
        assert len(used)==64
        div=b['diversity'][:96]+extras[t].tolist()
        assert all(rows[i]['role']=='fit' and rows[i]['source']=='spin' for i in b['geometry']+b['h']+div[:64])
        assert all(rows[i]['role']=='fit' and rows[i]['source']=='catalog' for i in div[64:96])
        plans.append(dict(pos=positive,div=div,geo=b['geometry'],h=b['h'],weights=b['weights'],names=b['names']))
    return plans


def projection(model,smooth,preserve,identity):
    params=list(model.encoder.parameters())
    def gradient(loss):
        return torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)])
    gs,gp,gi=map(gradient,(smooth,preserve,identity))
    rec=dict(smooth_norm=gs.norm().item(),preserve_norm=gp.norm().item(),identity_norm=gi.norm().item())
    for name,v in [('preserve',gp),('identity',gi)]:
        rec[name+'_cosine']=F.cosine_similarity(gs,v,dim=0).item()
        rec[name+'_projection_over_smooth']=((gs@v)/(gs@gs).clamp_min(1e-20)).item()
    return rec,gs,torch.cat([p.detach().flatten() for p in params])


def train():
    assert not any(DEST.glob('*.pt'))
    stamp=read(DEST/'cache_receipt.json')
    assert all(digest(DEST/n)==v for n,v in stamp['sha'].items())
    data=read(DEST/'manifest.json')
    bank,rows=load_fit_bank()
    plans=schedule(data,rows)
    write('training_schedule.json',plans,DEST)
    sched_hash=digest(DEST/'training_schedule.json')
    synth=np.load(DEST/'synthetic.npy')[:,0]
    teacher=[]
    for p in sorted(DATA.glob('cache_*/done.json')):
        assert read(p)['proposed_sha']==digest(p.parent/'proposed.npy')
        teacher.append(np.load(p.parent/'proposed.npy'))
    teacher=F.normalize(torch.from_numpy(np.concatenate(teacher)).float()).numpy()
    caps=read(AN/'instance_aware/reference_caps.json')
    torch.manual_seed(0); initial=Factorized()
    t=monotonic()
    x=F.normalize(torch.from_numpy(np.concatenate([bank,synth])).cuda())
    groups=torch.tensor(np.unique([r['group'] for r in rows],return_inverse=True)[1],device='cuda')
    targets=torch.arange(64,device='cuda')
    ab.weighted_quantile=fast_quantile
    for arm in ('Control','Proposed'):
        model=deepcopy(initial).cuda(); opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
        history=[]; moments=[]; block=[]
        for step,b in enumerate(tqdm(plans,desc=arm,mininterval=8),1):
            pos=np.asarray(b['pos'])
            raw=x[pos[:,0].tolist()+pos[:,1].tolist()+b['geo']+b['h']+b['div']]
            h=model.codes(raw); z=F.normalize(h)
            a,c=h[:128].chunk(2)
            logits=F.normalize(a[:,:736])@F.normalize(c[:,:736]).T/.1
            identity=(F.cross_entropy(logits,targets)+F.cross_entropy(logits.T,targets))/2
            recon=1-(model.recover(h[:128,:736],h[:128,736:])*raw[:128]).sum(1).mean()
            yg,yh,yd=z[128:].split([128,128,128])
            xg,xh,xd=raw[128:].split([128,128,128])
            wins=[dict(weight=w,id=k) for w,k in zip(b['weights'],b['names'])]
            w=x.new_tensor(b['weights'])
            pr=teacher[b['geo']]
            terms=ab.batch_terms(yg,pr[:80].reshape(16,5,768),wins)
            far=ab.weighted_mean(1-(xg[:80].reshape(16,5,768)[:,2]*xg[80:96]).sum(-1),w)
            within=ab.weighted_mean(torch.from_numpy(.5*((pr[96::2]-pr[97::2])**2).sum(1)).cuda(),w)
            _,hinge,_=ab.preservation_loss(yh,xh,None,ab.weighted_mean(terms['d90'],w),ab.weighted_mean(terms['within'],w),far,within)
            xr=xd@model.rotation
            group=groups[b['div']];mask=group[:,None]==group
            teacher_logits=(xr@xr.T/.1).masked_fill(mask,-1e4)
            student_logits=(yd@xr.T/.1).masked_fill(mask,-1e4)
            kl=F.kl_div(student_logits.log_softmax(1),teacher_logits.softmax(1),reduction='batchmean')
            point=(yd-xr).square().sum(1).mean()
            preserve=recon+hinge+kl+point
            smooth,_=ab.smoothness(terms,wins,caps['caps'],caps['proposed'])
            diagnostic=arm=='Proposed' and step in (1,250,500,750,1000)
            if diagnostic:
                rec,gs,before=projection(model,smooth,preserve,identity)
            opt.zero_grad(set_to_none=True)
            (identity+preserve+(smooth if arm=='Proposed' else 0)).backward()
            opt.step()
            if diagnostic:
                delta=torch.cat([p.detach().flatten() for p in model.encoder.parameters()])-before
                rec.update(step=step,actual_update_smooth_dot=float(gs@delta))
                moments.append(rec)
            block.append(torch.stack([identity,preserve,smooth]).detach())
            if step%100==0:
                values=torch.stack(block).mean(0).tolist()
                assert np.isfinite(values).all()
                history.append(dict(step=step,identity=values[0],preserve=values[1],smooth=values[2]));block=[]
        torch.save(dict(step=step,arm=arm,model=model.state_dict(),schedule=sched_hash,protocol=digest(DEST/'protocol.json')),DEST/(arm+'.pt'))
        write(arm+'_history.json',dict(blocks=history,gradients=moments),DEST)
    torch.cuda.synchronize()
    write('fit_receipt.json',dict(seconds=monotonic()-t,schedule=sched_hash,device=torch.cuda.get_device_name()),DEST)


if __name__=='__main__':
    torch.set_num_threads(2)
    train()
