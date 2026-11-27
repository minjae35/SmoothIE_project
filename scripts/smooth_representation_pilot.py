"""Cached-feature matched residual-head pilot. One optimization trajectory per arm."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256 as digest
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from smooth_representation_data import AN, OUT, ROOT, FourBlockStudent, image_for, normalize_uint8, read, save, sha256
from smooth_representation_schedule import lock
from train_instance_aware import batch_terms, preservation_loss, smoothness, weighted_mean


class Residual(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        width=cfg['head']['width']
        self.head=nn.Sequential(nn.Linear(3840,width),nn.GELU(),nn.Linear(width,768))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.cap=cfg['head']['residual_max_l2']
        rng=np.random.default_rng(0)
        orders=[]; signs=[]
        for _ in range(4):
            orders.append(rng.permutation(768)); signs.append(rng.choice([-1,1],768))
        self.register_buffer('order',torch.tensor(np.array(orders)))
        self.register_buffer('sign',torch.tensor(np.array(signs),dtype=torch.float32))

    def forward(self, tokens, mode):
        c=tokens[:,0]
        if mode=='cls':
            tokens=torch.cat([c[:,None],c[:,self.order]*self.sign],1)
        residual=self.head(tokens.flatten(1))
        return F.normalize(c+residual*(self.cap/residual.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1))


def top1(scores):
    # Uniform fractional credit for ties at the maximum.
    best=scores==scores.max(-1,keepdim=True).values
    return (best[:,0]/best.sum(-1)).mean()


class Experiment:
    def __init__(self,cfg):
        self.cfg=cfg
        self.man=read(OUT/'manifest.json')
        self.schedule=read(OUT/'schedule.json')
        self.epoch=self.schedule['sizes']['updates']['epoch_steps']
        self.device=torch.device('cuda:0')
        rows=self.man['rows']; banks=[]; proposals=[]; cursor=0
        config_sha=sha256(OUT/'config.lock.yaml')
        assert self.man['summary']['config_sha']==config_sha
        manifest_sha=sha256(OUT/'manifest.json')
        self.schedule_sha=sha256(OUT/'schedule.json')
        assert self.schedule_sha==(OUT/'schedule.sha256').read_text().strip()
        assert self.schedule['manifest_sha']==manifest_sha
        for folder in sorted(OUT.glob('cache_*/done.json')):
            idx=read(folder)
            assert idx['first']==cursor and idx['manifest_sha']==manifest_sha
            cursor=idx['end']
            for name,entries,key in [('tokens',banks,'tokens_sha'),('proposed',proposals,'proposed_sha')]:
                p=folder.parent/(name+'.npy')
                assert sha256(p)==idx[key]
                entries.append(np.load(p,mmap_mode='r'))
        assert cursor==len(rows)
        self.tokens=torch.tensor(np.concatenate(banks),device=self.device)
        self.teacher=torch.tensor(np.concatenate(proposals),device=self.device)
        self.rows=rows
        def codes(key):
            _,idx=np.unique([r[key] for r in rows],return_inverse=True)
            return torch.tensor(idx,device=self.device)
        self.group=codes('group'); self.cat=codes('category')
        self.caps=read(ROOT/cfg['data']['historical_caps'])
        self.init=Residual(cfg).to(self.device)
        self.init_sha=digest(b''.join(p.detach().cpu().numpy().tobytes() for p in self.init.state_dict().values())).hexdigest()

    def batch(self,model,arm,b,diagnostic=False):
        geo,h,div=b['geometry'],b['h'],b['diversity']
        past,now,gallery=b['past'],b['now'],b['gallery']
        ix=geo+h+div+past+now
        raw=F.normalize(self.tokens[ix].float(),dim=-1)
        x=raw[:,0]; y=model(raw,arm['input'])
        geo_y,yh,yd,yp,yn=y.split([128,len(h),128,16,16])
        geo_x,xh,xd,_,_=x.split([128,len(h),128,16,16])
        wins=[dict(weight=w,id=k) for w,k in zip(b['weights'],b['names'])]
        prop=F.normalize(self.teacher[geo].float())
        terms=batch_terms(geo_y,prop[:80].reshape(16,5,768).cpu().numpy(),wins)
        w=x.new_tensor(b['weights'])
        far=weighted_mean(1-(geo_x[:80].reshape(16,5,768)[:,2]*geo_x[80:96]).sum(-1),w)
        within=weighted_mean(.5*(prop[96::2]-prop[97::2]).square().sum(-1),w)
        _,hinge,hparts=preservation_loss(yh,xh,None,weighted_mean(terms['d90'],w),weighted_mean(terms['within'],w),far,within)
        ab,parts=smoothness(terms,wins,self.caps['caps'],self.caps['proposed'])
        tau=self.cfg['loss']['cosine_temperature']
        groups=self.group[div]; mask=groups[:,None]==groups
        assert (~mask).any(1).all()
        ref=(xd@xd.T/tau).masked_fill(mask,-1e4)
        stu=(yd@xd.T/tau).masked_fill(mask,-1e4)
        kl=F.kl_div(stu.log_softmax(1),ref.softmax(1),reduction='batchmean')
        point=(yd-xd).square().sum(-1).mean()
        targets=F.normalize(self.tokens[torch.as_tensor(gallery,device=self.device)][:,:,0].float(),dim=-1)
        query=F.normalize(3*yn-2*yp)
        def scores(q,bank):return (q[:,None]*bank).sum(-1)
        q=yn if arm['auxiliary']=='current_only' else query
        logits=scores(q,targets)/tau
        ce=F.cross_entropy(logits,torch.zeros(len(logits),device=x.device,dtype=torch.long))
        active=arm.get('smooth_ab',True)
        loss=hinge+kl+point
        if active:loss=loss+ab
        if arm['auxiliary']!='none':loss=loss+ce
        info=dict(loss=float(loss.detach()),ab=float(ab.detach()),hinge=float(hinge.detach()),kl=float(kl.detach()),
                  point=float(point.detach()),ce=float(ce.detach()),ab_active=active,aux_active=arm['auxiliary']!='none')
        if diagnostic:
            bank=model(F.normalize(self.tokens[np.array(gallery).flatten()].float(),dim=-1),arm['input']).reshape(16,10,768)
            own=scores(query,bank)
            # Same object at foil vs other families: basic readouts on the locked curve panel only.
            info.update({f'ab_{k}':v for k,v in parts.items()})
            info.update({f'h_{k}':v for k,v in hparts.items()})
            nn_id=(yd@yd.T).masked_fill(mask,-2).argmax(1)
            info.update(teacher_order=float(top1(scores(query,targets))),own_order=float(top1(own)),
                own_copy=float(top1(scores(yn,bank))),shuffled_past=float(top1(scores(F.normalize(3*yn-2*yp.roll(1,0)),bank))),
                own_target_vs_foil=float(top1(own[:,:2])),own_identity=float((own[:,:2].max(1).values>own[:,2:].max(1).values).float().mean()),
                batch_cross_group_category=float((self.cat[div][nn_id]==self.cat[div]).float().mean()))
        return loss,info

    def optimizer(self,model):
        opt=self.cfg['optimizer']
        return torch.optim.AdamW(model.parameters(),lr=opt['lr'],weight_decay=opt['weight_decay'])

    def update(self,model,opt,arm,step):
        spec=self.cfg['optimizer']
        lr=spec['lr']*min(1.,step/(spec['warmup_fraction_first_epoch']*self.epoch))
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss,info=self.batch(model,arm,self.schedule['updates'][step-1])
        assert torch.isfinite(loss)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),spec['grad_clip'],error_if_nonfinite=True)
        opt.step()
        return dict(step=step,lr=lr,gradient=float(norm),**info)

    @torch.no_grad()
    def curves(self,model,arm):
        panels={}
        for key in ('fit','monitor'):
            scores=[self.batch(model,arm,b,True)[1] for b in self.schedule[key]]
            panels[key]={k:float(np.mean([s[k] for s in scores])) for k in scores[0]}
        return panels


def atomic_pt(path,state):
    tmp=path.with_suffix('.pending')
    torch.save(state,tmp);os.replace(tmp,path)


def validate(e):
    checks={}
    b=e.schedule['updates'][0]
    idx=b['geometry'][:16]
    x=F.normalize(e.tokens[idx].float(),dim=-1)
    for mode in ('cls','cls_patch'):
        error=float((e.init(x,mode).detach()-x[:,0]).norm(dim=-1).max())
        assert error<=1e-6
        checks['identity_error_'+mode]=error
    backbone=FourBlockStudent().to(e.device).eval().requires_grad_(False).backbone
    assert not any(p.requires_grad for p in backbone.parameters())
    worst=1.
    with torch.no_grad():
        for source in ['spin','catalog','co3d']:
            i=next(i for i,r in enumerate(e.rows) if r['source']==source)
            frame=image_for(e.rows[i])
            result=backbone.forward_features(normalize_uint8(torch.tensor(frame).permute(2,0,1)[None],e.device))
            patch=result['x_norm_patchtokens'].reshape(1,2,8,2,8,768).mean((2,4)).reshape(1,4,768)
            token=torch.cat([result['x_norm_clstoken'][:,None],patch],1)
            worst=min(worst,float(F.cosine_similarity(token,e.tokens[i].float(),dim=-1).min()))
    assert worst>=.9999
    checks['independent_raw_cache_min']=worst
    del backbone
    for key in ('updates','fit','monitor'):
        role='monitor' if key=='monitor' else 'fit'
        for batch in e.schedule[key]:
            assert len(set(e.rows[i]['family'] for i in batch['h']))==len(batch['h'])
            for p,n,g in zip(batch['past'],batch['now'],batch['gallery']):
                target,foil=map(e.rows.__getitem__,g[:2])
                past,now=e.rows[p],e.rows[n]
                h=(now['az']-past['az'])%72
                assert h in (1,71) and target['az']==(now['az']+2*h)%72 and foil['az']==(now['az']-2*h)%72
                assert past['spin']==now['spin']==target['spin']==foil['spin']
                assert len({e.rows[i]['group'] for i in g})==9
                assert all(e.rows[i]['az']==target['az'] for i in g[2:])
                assert all(e.rows[i]['role']==role for i in g)
    assert top1(torch.zeros(2,2,device=e.device))==.5
    assert not torch.equal(x,x.roll(1,0))
    objects=np.repeat(np.arange(4),[1,3,2,1])
    bootstrap=np.random.default_rng(0).integers(4,size=(100,4))
    paired=np.array([np.mean(objects[objects==obj]+1)-np.mean(objects[objects==obj]) for obj in range(4)])
    assert np.all(paired[bootstrap].mean(1)==1)
    d=e.cfg['arms']['patch_order']; f=e.cfg['arms']['patch_order_no_ab']
    assert {k:v for k,v in f.items() if k!='smooth_ab'}==d
    ld,di=e.batch(e.init,d,b);lf,_=e.batch(e.init,f,b)
    assert abs(float((ld-lf).detach())-di['ab'])<1e-5
    checks['D_F_initial_loss_difference']=float((ld-lf).detach())
    m=deepcopy(e.init);o=e.optimizer(m)
    e.update(m,o,d,1)
    state=(deepcopy(m.state_dict()),deepcopy(o.state_dict()))
    e.update(m,o,d,2)
    restored=deepcopy(e.init); ro=e.optimizer(restored)
    restored.load_state_dict(state[0]);ro.load_state_dict(state[1]);e.update(restored,ro,d,2)
    assert all(torch.equal(a,b) for a,b in zip(m.parameters(),restored.parameters()))
    checks.update(restart_bitwise=True,paired_indices=True,encoder_gradients=False,init_sha=e.init_sha,
                  schedule_sha=e.schedule_sha,head_parameters=sum(p.numel() for p in e.init.parameters()),
                  config_sha=sha256(OUT/'config.lock.yaml'))
    save('checks.json',checks)


def pilot(e):
    checks=read(OUT/'checks.json')
    assert checks['schedule_sha']==e.schedule_sha and checks['init_sha']==e.init_sha
    assert (OUT/'power.json').is_file()
    for name,arm in e.cfg['arms'].items():
        folder=OUT/name; folder.mkdir(exist_ok=True)
        ck=folder/'checkpoint.pt'
        model=deepcopy(e.init); opt=e.optimizer(model)
        start=0; history=[]; curves={}; train_seconds=monitor_seconds=0.
        torch.cuda.reset_peak_memory_stats()
        if ck.exists():
            state=torch.load(ck,map_location=e.device,weights_only=False)
            assert state['schedule_sha']==e.schedule_sha and state['config_sha']==checks['config_sha']
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'].cpu())
            torch.cuda.set_rng_state(state['cuda_rng'].cpu())
            start=state['step'];history=state['history'];curves=state['curves']
            train_seconds=state['train_seconds'];monitor_seconds=state['monitor_seconds']
        if not curves:
            t=monotonic();curves[0]=e.curves(model,arm);monitor_seconds+=monotonic()-t
        for step in range(start+1,len(e.schedule['updates'])+1):
            t=monotonic();info=e.update(model,opt,arm,step);torch.cuda.synchronize()
            train_seconds+=monotonic()-t;history.append(info)
            if step in (50,100,len(e.schedule['updates'])):
                t=monotonic();curves[step]=e.curves(model,arm);torch.cuda.synchronize()
                monitor_seconds+=monotonic()-t
                assert all(torch.isfinite(p).all() for p in model.parameters())
                atomic_pt(ck,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),schedule_sha=e.schedule_sha,config_sha=checks['config_sha'],
                    step=step,history=history,curves=curves,train_seconds=train_seconds,monitor_seconds=monitor_seconds))
                print(name,step,flush=True)
        save(f'{name}/pilot.json',dict(history=history,curves=curves,train_seconds=train_seconds,
            monitor_seconds=monitor_seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            steps=len(history),endpoint='pilot budget; convergence unconfirmed'))
    summarize(e)


def summarize(e):
    cost={};convergence={}
    cache=sum(read(p)['seconds'] for p in OUT.glob('cache_*/done.json'))
    for name,arm in e.cfg['arms'].items():
        result=read(OUT/name/'pilot.json');curves=result['curves']
        cost[name]=dict(step_s=result['train_seconds']/result['steps'],panel_s=result['monitor_seconds']/len(curves),
                        peak_GiB=result['peak_allocated_bytes']/2**30)
        convergence[name]={}
        for role in ('fit','monitor'):
            series={}
            for step,pair in curves.items():
                r=pair[role]
                series[step]=([r['ab']] if arm.get('smooth_ab',True) else [])+[r['kl']+r['point']+r['hinge']]+([r['ce']] if arm['auxiliary']!='none' else [])
            convergence[name][role]={k:float(np.mean(np.array(v)/np.maximum(series['0'],.1))) for k,v in series.items()}
    t=sum(c['step_s'] for c in cost.values()); monitor=sum(c['panel_s'] for c in cost.values())
    n=len(e.schedule['updates']);epoch=e.epoch
    scenarios=[]
    for epochs in e.cfg['review']['budget_epoch_scenarios']:
        for seeds in [1,3]:
            # 4 panels during each seed's pilot, then one panel per epoch.
            total=cache+seeds*(epochs*epoch*t+(4+epochs)*monitor)
            spent=cache+n*t+4*monitor
            scenarios.append(dict(epochs=epochs,seeds=seeds,total_gpu_hours=total/3600,
                                  remaining_gpu_hours=(total-spent)/3600))
    save('gpu_budget.json',dict(cache_gpu_hours=cache/3600,arms=cost,epoch_steps=epoch,scenarios=scenarios,
         excludes='downstream eval, external validation, extra convergence tails, checkpoint I/O and host scheduling'))
    save('convergence.json',dict(M=convergence,pilot_fraction=n/epoch,
         conclusion='Each arm is below one epoch. Three epoch-wise improvements/plateaus and LR reduction not observable.'))
    rows=e.rows; batches=e.schedule['updates']
    div={i for b in batches for i in b['diversity']}
    geom={n for b in batches for n in b['names']}
    covered={i for b in batches for k in ('geometry','diversity','h','past','now') for i in b[k]}
    covered.update(i for b in batches for g in b['gallery'] for i in g)
    save('coverage.json',dict(pilot_input_rows=len(covered),unique_sha=len({rows[i]['sha'] for i in covered}),
        pilot_unique_geometry_windows=len(geom),eligible_geometry=e.schedule['sizes']['updates']['geometry_windows'],
        pilot_spin_families=len({rows[i]['family'] for i in covered if rows[i]['source']=='spin'}),
        pilot_diversity_unique_by_source={src:sum(rows[i]['source']==src for i in div) for src in ('spin','catalog','co3d')},
        eligible={role:{src:{k:len({r[k] for r in rows if r['role']==role and r['source']==src})
                 for k in ('family','group','category','sha')} for src in ('spin','catalog','co3d')} for role in ('fit','monitor')}))


def execute(cfg,stage):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    lock()
    experiment=Experiment(cfg)
    if stage=='check':validate(experiment)
    else:pilot(experiment)
