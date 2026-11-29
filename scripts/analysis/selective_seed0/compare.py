"""One locked seed-0 development decision after all three endpoints are available."""
import json,time,hashlib
from collections import defaultdict
import numpy as np
from surface import OUT,ROOT,write,torch
NAMES=['frozen','control','local','global']
COLS=['d2','mrr','pck','margin']
def summarize(name):
    folder=OUT/name;pairs=json.loads((folder/'synthetic_pairs.json').read_text())
    with np.load(folder/'synthetic_points.npz') as f:data=f['metrics'];easy=f['color_easy']
    assert len(data)==len(easy)==729543 and len(pairs)==124*24*8
    tab=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));tails=defaultdict(list)
    start=0
    for uid,bi,src,tgt,delta,n in pairs:
        vals=data[start:start+n];e=easy[start:start+n];start+=n
        if not n:continue
        tails[delta,uid].append(vals[:,0])
        for group,sub in [('all',vals),('color_easy',vals[e==1]),('color_hard_tied',vals[e==0])]:
            if not len(sub):continue
            for j,col in enumerate(COLS):
                x=sub[:,j];x=x[np.isfinite(x)]
                if len(x):tab[group,uid][delta][col].append(float(x.mean(dtype=np.float64)))
    per={};group_means={}
    for (group,uid),angles in tab.items():
        row={}
        for col in COLS:
            values=[]
            for delta,measures in angles.items():
                v=measures.get(col)
                if v:
                    row[f'{col}_{delta}']=float(np.mean(v));values.append(row[f'{col}_{delta}'])
            if values:row[col]=float(np.mean(values))
        per.setdefault(group,{})[uid]=row
    for group,objs in per.items():
        keys=set.union(*(set(o) for o in objs.values()))
        group_means[group]={k:float(np.mean([o[k] for o in objs.values() if k in o])) for k in sorted(keys)}
    p95_angle={};perp={}
    for angle in (2,5,10,30):
        selected={uid:arr for (delta,uid),arr in tails.items() if delta==angle}
        x=[];w=[]
        for uid,arrays in selected.items():
            y=np.concatenate(arrays);ww=np.concatenate([np.full(len(a),1/(len(a)*len(arrays))) for a in arrays])
            if angle==5:
                order=np.argsort(y);perp[uid]=float(y[order][np.searchsorted(ww[order].cumsum(),.95)])
            x.append(y);w.append(ww/len(selected))
        x=np.concatenate(x);w=np.concatenate(w);order=np.argsort(x)
        p95_angle[angle]=float(x[order][np.searchsorted(w[order].cumsum(),.95)])
    pooled_p95=p95_angle[5]
    vals=group_means['all']
    real=json.loads((folder/'real_scores.json').read_text())
    main=dict(mrr=vals['mrr'],pck=vals['pck'],margin=vals['margin'],d5=vals['d2_5'],p95=pooled_p95,
              mean_object_p95=float(np.mean(list(perp.values()))),category=real['macro_category'],mae=real['pose_mae'],map=real['core_map'],r1=real['core_r1'])
    write(folder/'development.json',dict(primary=main,angle_p95=p95_angle,synthetic=group_means,objects=per,object_p95=perp,points=len(easy),
         color_easy=int((easy==1).sum()),color_hard_tied=int((easy==0).sum()),no_negative=int((easy<0).sum()),nonempty=len(per['all'])))
    return main,per['all'],real

def interval(a,b,groups=None):
    delta=np.array(a)-np.array(b);rng=np.random.default_rng(0)
    if groups is None:groups=[np.arange(len(delta))]
    samples=np.mean([delta[rng.choice(g,size=(10000,len(g)),replace=True)].mean(1) for g in groups],axis=0)
    return dict(difference=float(np.mean([delta[g].mean() for g in groups])),ci95=np.quantile(samples,[.025,.975]).tolist())

def run():
    dat={k:summarize(k) for k in NAMES};metrics={k:v[0] for k,v in dat.items()}
    c,l=metrics['control'],metrics['local'];f=metrics['frozen']
    checks=dict(control_mrr_above_frozen=c['mrr']>f['mrr'],aligned_mean_drop_10pct=l['d5']<=.9*c['d5'],aligned_p95_no_worse=l['p95']<=c['p95'],
                pck_drop_at_most_1pp=l['pck']>=c['pck']-.01,category_drop_at_most_1pp=l['category']>=c['category']-.01,core_map_positive=l['map']>c['map'])
    config=json.loads((OUT/'dev_lock.json').read_text());labels=np.array([r['product_type'] for r in config['cat']])
    contrasts={}
    for a,b in [('local','control'),('local','global'),('control','frozen')]:
        result={}
        for col in ['mrr','d2_5','pck','margin']:
            oa,ob=dat[a][1],dat[b][1];ids=sorted(i for i,r in oa.items() if col in r)
            result[col]=interval([oa[i][col] for i in ids],[ob[i][col] for i in ids])
        ra,rb=dat[a][2],dat[b][2];ids=sorted(ra['core'])
        result['map']=interval([ra['core'][i]['mAP'] for i in ids],[rb['core'][i]['mAP'] for i in ids])
        result['mae']=interval(ra['pose_mae_by_family'],rb['pose_mae_by_family'])
        result['category']=interval(ra['category_by_family'],rb['category_by_family'],[np.flatnonzero(labels==v) for v in np.unique(labels)])
        contrasts[a+'_minus_'+b]=result
    pt=json.loads((OUT/'process_times.json').read_text());rt={}
    for k in NAMES[1:]:
        done=json.loads((OUT/k/'finished.json').read_text());logs=[json.loads(x) for x in (OUT/k/'log.jsonl').read_text().splitlines()]
        assert done['step']==logs[-1]['step']==10000 and [x['step'] for x in logs]==list(range(100,10001,100))
        ck=torch.load(OUT/k/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert ck['step']==10000 and ck['seed']==0 and ck['arm']==k
        assert all(p['lr']==1e-5 and p['weight_decay']==1e-4 for p in ck['optimizer']['param_groups'])
        assert sum(v.numel() for v in ck['model'].values())==49152
        rt[k]=dict(begin_updates=done['begin'],end=done['end'],
                   optimizer_wall_s=done['wall_s'],first100_s=logs[0]['elapsed'],input_wait_s=sum(x['input_wait_s'] for x in logs),clips=done['clips'])
    ev=[json.loads((OUT/f'eval_{tag}.json').read_text()) for tag in ['frozen_control_local','global']]
    train0=min(r['begin_updates'] for r in rt.values());train1=max(r['end'] for r in rt.values())
    seg=sorted((e['begin'],e['end']) for e in ev)
    evalspan=max(b for a,b in seg)-min(a for a,b in seg)
    overlap=lambda a,b,c,d:max(0,min(b,d)-max(a,c))
    union=sum(b-a for a,b in seg)-overlap(*seg[0],*seg[1])
    et=dict(train_span_s=train1-train0,eval_span_s=evalspan,eval_active_union_s=union,
            eval_train_overlap_s=sum(overlap(train0,train1,a,b) for a,b in seg)-max(0,min(train1,seg[0][1],seg[1][1])-max(train0,seg[0][0],seg[1][0])),
            through_model_scoring_s=max(e['end'] for e in ev)-train0,eval_groups=ev,initial_update_loop=train0,initial_process_launch=min(pt[k]['launch'] for k in ('control','local')))
    res=np.loadtxt(OUT/'resource_samples.csv',delimiter=',',ndmin=2);gpu={}
    for i in range(2):
        a=res[(res[:,1]==i)&(res[:,0]>=train0)&(res[:,0]<=max(e['end'] for e in ev))];gpu[i]=dict(samples=len(a),mean_util=float(a[:,2].mean()),peak_mib=int(a[:,3].max()),first_sample=float(a[0,0]))
    for k,r in rt.items():
        device=1 if k=='local' else 0
        a=res[(res[:,1]==device)&(res[:,0]>=r['begin_updates'])&(res[:,0]<=r['end'])]
        logs=[json.loads(x) for x in (OUT/k/'log.jsonl').read_text().splitlines()]
        seconds=sum(v['window_s'] for v in logs[1:])
        r.update(sample_count=len(a),sampled_mean_gpu=float(a[:,2].mean()),sampled_peak_mib=int(a[:,3].max()),
                 after_100_updates_per_s=9900/seconds,after_100_loader_wait_fraction=sum(v['input_wait_s'] for v in logs[1:])/seconds)
    write(OUT/'results.json',dict(metrics=metrics,checks=checks,expand=all(checks.values()),d5_relative_reduction=1-l['d5']/c['d5'],
          contrasts=contrasts,training=rt,timing=et,sampled_gpu=gpu,seed=0,independent_scores=0))
if __name__=='__main__':run()
