"""Synchronized A–F training. Only curve-monitor artifacts are used for stopping."""
import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
import yaml

import smooth_representation_pilot as pilot
from smooth_representation_schedule import build
from prepare_smooth_representation_main import DATA, DEST
from smooth_representation_data import read, sha256
from audit_smooth_representation_exclusions import write

def scores(panel,arm):
    values=[panel['hinge']+panel['kl']+panel['point']]
    if arm.get('smooth_ab',True):values.append(panel['ab'])
    if arm['auxiliary']!='none':values.append(panel['ce'])
    return np.array(values)

def worker(gpu,epoch):
    pilot.OUT=DATA
    cfg=yaml.safe_load((DATA/'config.lock.yaml').read_text())
    torch.manual_seed(0);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    e=pilot.Experiment(cfg)
    assert e.init_sha==read(DATA.parent.parent/'pilot_seed0_v1_1/checks.json')['init_sha']
    with gzip.open(DEST/f'schedule_{epoch:03}.json.gz','rt') as h:batches=json.load(h)
    assert len(batches)==e.epoch
    state=read(DEST/'training_state.json')
    scales=state['lr_multiplier']
    optcfg=cfg['optimizer']
    # Identical sorted threshold selection; copy once instead of synchronizing each scalar.
    import train_instance_aware as legacy
    original=legacy.weighted_quantile
    def quantile(values,weights,keys,level):
        v=values.detach().cpu().tolist();w=weights.detach().cpu().tolist()
        order=sorted(range(len(v)),key=lambda i:(v[i],keys[i]))
        cutoff=float(weights.detach().sum());covered=0.
        for i in order:
            covered+=w[i]
            if covered/cutoff>=level:break
        return values[i]
    val=torch.tensor([.1,.3,.1,.2],device=e.device);w=torch.tensor([1.,1.,.5,.5],device=e.device)
    for q in (.1,.5,.9,.95):
        assert torch.equal(original(val,w,list('abcd'),q),quantile(val,w,list('abcd'),q))
    legacy.weighted_quantile=quantile
    for name in list(cfg['arms'])[gpu::2]:
        arm=cfg['arms'][name];folder=DEST/name;folder.mkdir(exist_ok=True)
        output=folder/f'epoch_{epoch:03}.json'
        if output.exists():continue
        model=deepcopy(e.init);opt=e.optimizer(model)
        if epoch>1:
            state_model=torch.load(folder/'latest.pt',map_location=e.device,weights_only=False)
            assert state_model['epoch']==epoch-1 and state_model['data']==e.man['summary']['config_sha'] and state_model['manifest']==e.schedule['manifest_sha']
            opt.load_state_dict(state_model['optimizer']);model.load_state_dict(state_model['model'])
        if epoch==1:
            init=e.curves(model,arm)
            (folder/'initial.json').write_text(json.dumps(init))
        init=read(folder/'initial.json')
        start=time.monotonic();losses=[]
        for pos,batch in enumerate(batches):
            step=(epoch-1)*e.epoch+pos+1
            lr=optcfg['lr']*scales*min(1.,step/(optcfg['warmup_fraction_first_epoch']*e.epoch))
            for group in opt.param_groups:group['lr']=lr
            opt.zero_grad(set_to_none=True)
            loss,info=e.batch(model,arm,batch)
            if not torch.isfinite(loss):raise ValueError((name,epoch,step,'nonfinite loss'))
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),optcfg['grad_clip'],error_if_nonfinite=True)
            opt.step()
            losses.append(dict(step=step,gradient=float(grad),lr=lr,**info))
        torch.cuda.synchronize()
        seconds=time.monotonic()-start
        curves=e.curves(model,arm)
        M={k:float(np.mean(scores(curves[k],arm)/np.maximum(.1,scores(init[k],arm)))) for k in init}
        assert all(np.isfinite(list(M.values()))) and all(torch.isfinite(p).all() for p in model.parameters())
        with gzip.open(folder/f'train_{epoch:03}.json.gz','wt') as h:json.dump(losses,h)
        pilot.atomic_pt(folder/f'model_{epoch:03}.pt',model.state_dict())
        # Commit the epoch report before advancing the resumable optimizer state.
        pending=folder/'latest_next.pt'
        pilot.atomic_pt(pending,dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                       manifest=e.schedule['manifest_sha'],data=e.man['summary']['config_sha']))
        report=dict(epoch=epoch,steps=step,learning_rate=lr,M=M,curves=curves,gpu_seconds=seconds,
                    schedule=sha256(DEST/f'schedule_{epoch:03}.json.gz'))
        path=output.with_suffix('.pending');path.write_text(json.dumps(report,allow_nan=False))
        pending.replace(folder/'latest.pt');path.replace(output)
        print(name,epoch,M,seconds,flush=True)

def supervise():
    cfg=yaml.safe_load((DATA/'config.lock.yaml').read_text())
    arms=list(cfg['arms']);sched=cfg['schedule']
    m=read(DATA/'manifest.json')
    first=read(DATA/'schedule.json')
    length=first['sizes']['updates']['epoch_steps']
    state_path=DEST/'training_state.json'
    if not state_path.exists():
        write('training_state.json',dict(epoch=0,lr_multiplier=1.,best={a:None for a in arms},
            patience={a:0 for a in arms},history=[],stop=False,reason='running'))
    while True:
        s=read(state_path)
        if s['stop']:return
        ep=s['epoch']+1;path=DEST/f'schedule_{ep:03}.json.gz'
        if not path.exists():
            batches,_=build(m,'fit',ep-1,length)
            if ep==1:assert batches[:len(first['updates'])]==first['updates']
            temp=path.with_suffix('.pending')
            with gzip.open(temp,'wt',compresslevel=2) as h:json.dump(batches,h,separators=(',',':'))
            temp.replace(path)
        processes=[]
        for gpu in range(2):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8')
            processes.append(subprocess.Popen([sys.executable,__file__,'--worker',str(gpu),'--epoch',str(ep)],env=env))
        codes=[p.wait() for p in processes]
        if any(codes):raise RuntimeError((ep,codes))
        reports={a:read(DEST/a/f'epoch_{ep:03}.json') for a in arms}
        history={a:r['M'] for a,r in reports.items()}
        s['history'].append(history); s['epoch']=ep
        for a in arms:
            val=history[a]['monitor']
            if s['best'][a] is None or val<s['best'][a]*(1-sched['plateau_relative']):
                s['best'][a]=val;s['patience'][a]=0
            else:s['patience'][a]+=1
        if min(s['patience'].values())>=sched['plateau_patience_epochs']:
            if s['lr_multiplier']==1.:
                s['lr_multiplier']=sched['first_lr_multiplier'];s['lr_reduced_after']=ep
                s['patience']={a:0 for a in arms}
                s['best']={a:history[a]['monitor'] for a in arms}
            else:s['stop']=True;s['reason']='all six plateaued at reduced LR'
        if ep%sched['budget_review_interval_epochs']==0:
            hours=sum(read(DEST/a/f'epoch_{j:03}.json')['gpu_seconds'] for a in arms for j in range(1,ep+1))/3600
            write(f'budget_epoch_{ep:03}.json',dict(epoch=ep,training_gpu_hours=hours,
                  per_arm_patience=s['patience'],lr=s['lr_multiplier'],decision='stop' if s['stop'] else 'continue by registered convergence rule'))
        if s['stop']:
            common=int(np.argmin([np.mean([h[a]['monitor'] for a in arms]) for h in s['history']]))+1
            ends={}
            for a in arms:
                h=s['history'];v=[x[a]['monitor'] for x in h]; own=int(np.argmin(v))+1
                flags=[]
                for j in range(3,len(h)):
                    flags.append(h[j][a]['fit']<=.98*h[j-3][a]['fit'] and v[j]>1.02*min(v[:j+1]))
                ends[a]=dict(own=own,gap=(v[common-1]-min(v))/max(min(v),.1),
                             improving_at_common=common<4 or v[common-1]<.99*v[common-4],
                             overfit=any(all(flags[i:i+3]) for i in range(len(flags)-2)))
            write('endpoint.json',dict(common=common,trained_epochs=ep,endpoint_step=common*length,
                    per_arm=ends,reason=s['reason'],manifest=sha256(DATA/'manifest.json')))
        write('training_state.json',s)
        print('completed epoch',ep,'patience',s['patience'],'lr scale',s['lr_multiplier'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int);parser.add_argument('--epoch',type=int)
    args=parser.parse_args()
    if args.worker is None:supervise()
    else:worker(args.worker,args.epoch)
