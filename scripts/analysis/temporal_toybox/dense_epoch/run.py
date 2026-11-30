"""Matched one-epoch Toybox run, with immutable checkpoints and a resumable cursor."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import Batches, FIT, OUT, ROOT, STEPS, digest
from development import Development
sys.path.insert(0,str(ROOT/'scripts/analysis/temporal_toybox'))
from train import LoRAStudent, forward, init_hash

POINTS=(0,1460,2919,4378,STEPS)
MONITOR=[int(i) for i in np.linspace(128,STEPS-1,12)]


def write_json(path,values):
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(values,indent=1,allow_nan=False))
    tmp.replace(path)


def fresh():
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    model=LoRAStudent(rank=16,alpha=16,adapted_blocks=4).eval().cuda()
    opt=torch.optim.AdamW(model.trainable_parameters(),lr=1e-5,weight_decay=1e-4)
    return model,opt


def components(model,images):
    raw,frozen=forward(model,images)
    patches=F.normalize(raw,dim=-1)
    z=F.normalize(patches.mean(1),dim=-1).reshape(-1,4,768)
    logits=z[:,0]@z[:,1].T/.1
    labels=torch.arange(len(logits),device='cuda')
    rank=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
    keep=(1-(patches*F.normalize(frozen,dim=-1)).sum(-1)-.2).relu().mean()
    local=(z[:,0]-z[:,2]).square().sum(-1).mean()
    far=(z[:,0]-z[:,3]).square().sum(-1).mean()
    return dict(rank=rank,keep=keep,L=local,N=far)


def gradnorm(loss,params):
    grads=torch.autograd.grad(loss,params,retain_graph=True)
    return torch.stack([p.norm() for p in grads]).norm().item()


def calibrate(batches):
    model,_=fresh()
    pars=model.trainable_parameters()
    values=[]
    for i in range(128):
        terms=components(model,batches.load(i))
        values.append([gradnorm(terms[k],pars) for k in ('rank','L','N')])
        del terms
    med=np.median(values,axis=0)
    assert np.isfinite(med).all() and np.all(med>0)
    write_json(OUT/'calibration.json',dict(initial=init_hash(model),gradients=values,medians=med.tolist(),
               weights={'C':0.,'L':.1*med[0]/med[1],'N':.1*med[0]/med[2]}))


def update(model,opt,batches,step,arm,weight,probe=False):
    opt.zero_grad(set_to_none=True)
    terms=components(model,batches.load(step-1))
    term='N' if arm=='N' else 'L'
    loss=terms['rank']+.2*terms['keep']+weight*terms[term]
    pars=model.trainable_parameters()
    metrics={}
    if probe:
        metrics['rank_grad']=gradnorm(terms['rank'],pars)
        metrics['weighted_smooth_grad']=weight*gradnorm(terms[term],pars)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
    lr=1e-5*min(step/STEPS,1.)
    for group in opt.param_groups:
        group['lr']=lr
    opt.step()
    with torch.no_grad():
        metrics.update({k:v.item() for k,v in terms.items()})
        metrics.update(step=step,total=loss.item(),grad=norm.item(),lr=lr)
    return metrics


def cstate(model,opt,step,arm,initial,weight,elapsed,lock,batches):
    return dict(arm=arm,seed=0,model=model.lora_state(),optimizer=opt.state_dict(),step=step,
                initial=initial,lambda_smooth=weight,elapsed=elapsed,protocol_sha256=lock,
                next_epoch=step//STEPS,next_batch=step%STEPS,
                scheduler={'name':'linear_warmup_then_plateau','warmup_steps':STEPS,'last_step':step,
                           'peak_lr':1e-5,'epoch13_lr':3e-6},np_rng=np.random.get_state(),
                python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                amp='bfloat16_no_scaler',schedule_sha256=hashlib.sha256(batches.groups.tobytes()+batches.signs.tobytes()).hexdigest())


def restore(model,opt,state):
    model.load_lora_state(state['model'])
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    np.random.set_state(state['np_rng'])
    random.setstate(state['python_rng'])


def benchmark(batches,gpu):
    model,opt=fresh()
    out=[]
    for step in range(1,57):
        torch.cuda.synchronize()
        start=time.monotonic()
        update(model,opt,batches,step,'L',.5)
        torch.cuda.synchronize()
        if step>8:
            out.append(time.monotonic()-start)
    # Serialize and restore a disposable optimizer; replay one identical next batch.
    import io
    blob=io.BytesIO()
    torch.save(cstate(model,opt,56,'L',None,.5,0,None,batches),blob)
    x=update(model,opt,batches,57,'L',.5)
    reference=model.lora_state()
    blob.seek(0)
    restored,optimizer=fresh()
    restore(restored,optimizer,torch.load(blob,map_location='cpu',weights_only=False))
    other=update(restored,optimizer,batches,57,'L',.5)
    maxdiff=max((v-restored.lora_state()[k]).abs().max().item() for k,v in reference.items())
    if maxdiff>1e-8 or abs(x['total']-other['total'])>1e-6:
        raise RuntimeError(f'resume mismatch {maxdiff}')
    write_json(OUT/f'benchmark_{gpu}.json',dict(seconds=out,mean=np.mean(out),p90=np.quantile(out,.9),
               resume_max_weight_diff=maxdiff,resume_loss_diff=abs(x['total']-other['total']),
               gpu=torch.cuda.get_device_name(),disposable=True))


@torch.no_grad()
def monitor(model,batches,arm,weight):
    rows=[]
    for i in MONITOR:
        terms=components(model,batches.load(i))
        rows.append({k:v.item() for k,v in terms.items()})
    result={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    result['objective']=result['rank']+.2*result['keep']+weight*result['N' if arm=='N' else 'L']
    return result


def train(batches,arm,end):
    lock=digest(OUT/'protocol.json')
    cal=json.loads((OUT/'calibration.json').read_text())
    weight=cal['weights'][arm]
    folder=OUT/arm
    folder.mkdir(exist_ok=True)
    model,opt=fresh()
    initial=init_hash(model)
    assert initial==cal['initial']
    original=model.lora_state()
    dev=Development(model)
    start=0
    previous=sorted(folder.glob('step_*.pt'))
    elapsed=0.
    if previous:
        value=torch.load(previous[-1],weights_only=False,map_location='cpu')
        assert value['arm']==arm and value['protocol_sha256']==lock and value['lambda_smooth']==weight
        assert value['schedule_sha256']==hashlib.sha256(batches.groups.tobytes()+batches.signs.tobytes()).hexdigest()
        restore(model,opt,value)
        start=value['step']
        elapsed=value['elapsed']
    assert start<=end<=STEPS
    def record(step):
        path=folder/f'dev_{step:05d}.json'
        if path.exists():
            return
        result=dev.score(model)
        if step==0:
            historical=json.loads((ROOT/'outputs/smoothie_analysis/temporal_toybox/evaluation.json').read_text())
            assert abs(result['mean']['legacy_map']-historical['toybox']['map']['frozen'])<.002
        result.update(step=step,monitor=monitor(model,batches,arm,weight),
                      update_norm=float(np.sqrt(sum((v-original[k]).square().sum().item() for k,v in model.lora_state().items()))))
        write_json(path,result)
    if start in POINTS:
        record(start)
    t=time.monotonic()
    block=[]
    for step in range(start+1,end+1):
        block.append(update(model,opt,batches,step,arm,weight,step%512==0))
        if step%256==0 or step in POINTS or step==end:
            name=f'{step:05d}'
            state=cstate(model,opt,step,arm,initial,weight,elapsed+time.monotonic()-t,lock,batches)
            dest=folder/f'step_{name}.pt'
            if dest.exists():
                raise FileExistsError(dest)
            tmp=dest.with_suffix('.partial')
            torch.save(state,tmp)
            # Committing the checkpoint publishes the accompanying loss journal.
            log=folder/f'loss_{name}.json'
            if log.exists():
                assert json.loads(log.read_text())==block
            else:
                write_json(log,block)
            tmp.replace(dest)
            block=[]
            print(arm,step,round(state['elapsed'],1),flush=True)
        if step in POINTS:
            record(step)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('benchmark','calibrate','train'))
    ap.add_argument('--arm',choices=('C','L','N'))
    ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--end',type=int,choices=(2919,STEPS),default=STEPS)
    args=ap.parse_args()
    torch.set_num_threads(1)
    assert (OUT/'restore.json').exists()
    batches=Batches()
    if args.action=='benchmark':
        benchmark(batches,args.gpu)
    elif args.action=='calibrate':
        calibrate(batches)
    else:
        train(batches,args.arm,args.end)
