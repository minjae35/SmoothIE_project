"""Read the locked endpoints and evaluate the object-aware pair on development only."""
from collections import Counter
import csv

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from smoothie.data.store import abo_dirs, dataset_config, dataset_root

import sys
from pathlib import Path
_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path[:0] = [str(_SCRIPTS), str(_SCRIPTS / "experiments" / "smooth_representation")]
import eval_smooth_representation_main as ev
from eval_abo_secondary_objects import OUT as SECONDARY
from eval_abo_secondary_objects import identity
from prepare_object_aware_motion import DATA, DEST, OUT
from pilot_whole_partial import fixed_crop
from smooth_representation_data import AN, ROOT, FourBlockStudent, read, sha256, normalize_uint8
from smooth_representation_pilot import Residual
from summarize_smooth_representation import macro, video, spread, holm


@torch.inference_mode()
def reserve_tokens(rows):
    device=torch.device('cuda')
    backbone=FourBlockStudent().to(device).eval().backbone
    cfg=dataset_config()
    val_root=dataset_root("abo",cfg)/abo_dirs(cfg)["val"]
    inputs=[]
    for r in rows:
        for az,h in zip(r['views'],r['sha'],strict=True):
            s=r['spin']
            path=val_root/s[:2]/s/f'{s}_{az:02}.jpg'
            assert sha256(path)==h
            inputs.append(np.asarray(fixed_crop(path,r['square'])[0],np.uint8))
    result=[]
    for i in range(0,len(inputs),64):
        x=normalize_uint8(torch.from_numpy(np.stack(inputs[i:i+64])).permute(0,3,1,2),device)
        v=backbone.forward_features(x)
        p=v['x_norm_patchtokens'].reshape(-1,2,8,2,8,768).mean((2,4)).reshape(-1,4,768)
        result.append(F.normalize(F.normalize(torch.cat([v['x_norm_clstoken'][:,None],p],1),dim=-1).half().float(),dim=-1))
    return torch.cat(result)


def stat(record,labels,clips,families):
    groups=[np.flatnonzero(labels==c) for c in np.unique(labels)]
    ids=sorted(record['identity'])
    p=record['prediction']
    data=dict(d5=[record['geometry']['distances'][f]['d5'] for f in families],
              category=record['category']['category'], nearest=record['category']['nearest'],
              viewpoint=record['viewpoint'], map=[record['identity'][i]['mAP'] for i in ids],
              r1=[record['identity'][i]['recall_at_1'] for i in ids],action=record['action'],
              ordered=p['ordered']['q_top1'],gain=p['ordered']['gain'],copy=p['ordered']['copy_top1'],
              shuffle_past=p['shuffled_past']['q_top1'],shuffle_sequence=p['shuffled_sequence']['q_top1'])
    return {k:video(np.asarray(x),clips) if k=='action' else macro(np.asarray(x),groups if k in ('category','nearest') else [np.arange(len(x))]) for k,x in data.items()}


def summarize(raw,labels,clips,families):
    stats={k:stat(v,labels,clips,families) for k,v in raw.items()}
    means={k:{m:t[0] for m,t in v.items()} for k,v in stats.items()}
    def diff(arm,base,metric,margin=0,sign=1):
        s,a=stats[arm][metric];t,b=stats[base][metric]
        return spread(sign*(s-t),sign*(a-b),margin)
    intervals={}
    for name in raw:
        if name in ('patch_base','frozen','proposed'):continue
        intervals[name]={k:{metric:diff(name,k,metric) for metric in means[name]}
                         for k in ('control','patch_base','frozen','proposed') if k!=name}
    ni={}
    for metric,bases,bound,sign in [('category',['frozen'],-.01,1),('nearest',['frozen'],-.01,1),
                                 ('viewpoint',['frozen'],-2.5,-1),('map',['frozen','proposed'],-.002,1),
                                 ('r1',['frozen','proposed'],-.005,1)]:
        for base in bases:
            d=diff('candidate',base,metric,bound,sign)
            d['status']='pass' if d['lower']>bound else 'loss' if d['upper']<bound else 'unconfirmed'
            ni[metric+'_'+base]=d
    u={k:{b:diff('candidate',b,k,m) for b in ('frozen','proposed')} for k,m in [('map',.005),('category',.01)]}
    adj=holm({k:max(v['p'] for v in refs.values()) for k,refs in u.items()})
    matched={k:diff('candidate','control',k,m) for k,m in [('map',.005),('category',.01),('action',.01)]}
    gate=ev.geometry_gate(raw['candidate']['geometry'],raw['control']['geometry'])
    net={k:ev.contrast({f:v[k] for f,v in raw['frozen']['geometry']['families'].items()},
                       {f:v[k] for f,v in raw['candidate']['geometry']['families'].items()}) for k in ('paired','jerk')}
    smooth=all(gate['checks'][k] for k in ('windows_complete','d5_upper','p95_upper','d5_versus_frozen','excess','fixed_e','jerk','turning','candidate_preservation')) and all(v['passes_10'] for v in net.values())
    preserved=raw['candidate']['geometry']['preservation']['passed'] and all(v['status']=='pass' for v in ni.values())
    utility=all(ni[k]['status']=='pass' for k in ni if not k.startswith('viewpoint')) and min(adj.values())<.05
    return dict(means=means,comparisons=intervals,geometry=gate,net_vs_frozen=net,noninferiority=ni,
                structural=raw['candidate']['geometry']['preservation'],superiority=u,superiority_holm=adj,
                matched_superiority=matched,matched_holm=holm({k:v['p'] for k,v in matched.items()}),
                smoothness_pass=smooth,preservation_pass=preserved,utility_pass=utility,
                independent_generalization='unconfirmed',predictability='descriptive only')


def summarize_reserve(new,rows):
    old={}
    with (SECONDARY/'families.csv').open() as handle:
        for row in csv.DictReader(handle):
            model=old.setdefault(row['model'],{})
            model[row['family']]=row
    labels=np.array([r['category'] for r in rows])
    keep=np.array([Counter(labels)[c]>1 for c in labels])
    result={}
    for k in ('category','nearest','identity_top1','identity_margin'):
        mask=keep if k.startswith('identity') else np.ones(len(rows),bool)
        groups=[np.flatnonzero(labels[mask]==c) for c in np.unique(labels[mask])]
        values={name:np.array([float(records[r['family']][k]) for r,ok in zip(rows,mask) if ok])
                for name,records in old.items()}
        for name,rec in new.items():values[name]=np.asarray(rec[k])
        val={name:macro(v,groups) for name,v in values.items()}
        result[k]=dict(means={name:p for name,(p,_) in val.items()},candidate_minus={})
        x,draw=val['candidate']
        for name in ('control','patch_base','frozen','proposed'):
            y,ref=val[name]
            result[k]['candidate_minus'][name]=spread(x-y,draw-ref)
    return result


@torch.inference_mode()
def main():
    endpoint=read(OUT/'endpoint.json')
    cfg=yaml.safe_load((DATA/'config.lock.yaml').read_text())
    torch.backends.cuda.matmul.allow_tf32=False
    path=OUT/'evaluation'
    path.mkdir(exist_ok=True)
    rows,pairs,wins,plan=ev.prepare_readout()
    reserve=read(DEST/'abo_secondary_views.json')['rows']
    labels2=np.array([r['category'] for r in reserve])
    counts=Counter(labels2);keep=np.array([counts[c]>1 for c in labels2])
    tokens=reserve_tokens(reserve)
    frozen=ev.samples('geometry',None,None).reshape(64,72,768).astype(np.float64)
    _,proposed,_=ev.stack_cache(rows)
    with np.load(AN/'abo2000_multiview_diagnosis/features.npz') as bank:
        refs=bank['fit_labels'];labels=bank['dev_labels']
    with np.load(AN/'frozen_invertible_pilot/fit_features.npz') as f:ends=f['ends']
    lock=read(AN/'instance_aware/multiview_lock.json')['eval']
    ix={r['spin_id']:i for i,r in enumerate(rows)}
    clips=read(AN/'instance_aware/hmdb51_lock.json')['eval']
    core=[dict(frame=f"s{s['session']}/{s['object_id']}/{p.stem}",object_id=s['object_id'],category=s['category'],session=s['session']) for s in ev.list_sequences() for p in s['paths']]
    raw={n:read(DEST/'evaluation'/f'{n}.json') for n in ['frozen','proposed','patch_base']}
    reserve_out={}
    for arm in ('control','candidate'):
        for ep in dict.fromkeys([endpoint['common'], endpoint['own'][arm]]):
            name=arm if ep==endpoint['common'] else arm+'_own'
            model=Residual(cfg).cuda().eval()
            model.load_state_dict(torch.load(OUT/arm/f'model_{ep:03}.pt',map_location='cuda',weights_only=True))
            z=ev.samples('geometry',model,'cls_patch').reshape(64,72,768).astype(np.float64)
            reference=ev.samples('reference',model,'cls_patch')
            means=ev.unit(np.stack([reference[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
            del reference
            q=np.stack([z[ix[r['spin_id']],r['views']] for r in lock])
            flags=ev.family_flags(labels,refs,means,q)
            if name==arm:
                secondary=model(tokens,'cls_patch').cpu().numpy().reshape(-1,4,768).astype(np.float64)
                reserve_out[name]={**ev.family_flags(labels2,refs,means,secondary),**identity(ev.unit(secondary[keep]),labels2[keep])}
            cr=ev.samples('core',model,'cls_patch')
            raw[name]=dict(name=name,epoch=ep,category=flags,identity=ev.retrieval_by_object(dict(zip([r['frame'] for r in core],cr)),core),
                           action=ev.action(ev.samples('video',model,'cls_patch')),viewpoint=ev.pose(rows,z),
                           geometry=ev.geometry(rows,pairs,wins,z,proposed,frozen),prediction=ev.prediction(z,plan))
            ev.dump(path/f'{name}.json',raw[name])
            print('scored',name,ep,flush=True)
    decision=summarize(raw,labels,clips,[r['family'] for r in rows])
    decision['own_candidate_minus_control']={}
    for k in decision['means']['candidate']:
        names=[a+'_own' if a+'_own' in raw else a for a in ('candidate','control')]
        decision['own_candidate_minus_control'][k]=decision['means'][names[0]][k]-decision['means'][names[1]][k]
    ev.dump(path/'results.json',decision)
    ev.dump(path/'reserve_families.json',dict(families=[r['family'] for r in reserve],identity_mask=keep,models=reserve_out))
    ev.dump(path/'reserve_results.json',summarize_reserve(reserve_out,reserve))

if __name__=='__main__':main()
