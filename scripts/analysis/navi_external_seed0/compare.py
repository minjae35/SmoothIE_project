"""Equal-object paired NAVI comparisons and capture-cluster sensitivity."""
import time
from collections import Counter
from pathlib import Path
import numpy as np
from freeze import OUT,TRAIN,MANIFEST,read,save,sha

NAMES=('frozen','control','local','global')
POINT=('aligned','pck','endpoint_px','margin','mrr')
SUMMARY=(*POINT,'rotation_failure_penalized','failure','rotation_solved','acc5','acc10','identity','better_than_identity','inliers')
def finite_mean(v):
    v=np.asarray(v,dtype=float);v=v[np.isfinite(v)]
    return float(v.mean()) if len(v) else None
def pct95(y,w):
    o=np.argsort(y);return float(y[o][np.searchsorted(np.cumsum(w[o]),.95*w.sum())])
def common(x,mask):
    return np.where(mask,x,np.nan)

def by_object(ids,pair_ids,values):
    # Each consecutive duo is the forward and reverse direction of one pair.
    assert len(values)==2*len(pair_ids)
    arr=np.asarray(values,dtype=float).reshape(-1,2)
    pairs=[finite_mean(r) for r in arr]
    return {obj:finite_mean([v for v,i in zip(pairs,pair_ids) if i==obj]) for obj in ids}

def aggregate(cfg,name):
    d=OUT/name;records=read(d/'directions.json')
    with np.load(d/'points.npz') as f:a=f['values'];off=f['offsets']
    assert len(records)==940 and len(a)==92825
    assert [r['id'] for r in records]==[pid for pid in cfg['pair_ids'] for _ in (0,1)]
    ids=cfg['objects'];pids=[r['object'] for r in records[::2]]
    counts=Counter(pids);weight=np.empty(len(a));owners=np.empty(len(a),dtype='i4')
    directions=[]
    for j,r in enumerate(records):
        lo,hi=off[j:j+2];v=a[lo:hi]
        assert hi-lo==r['n'] and r['direction']==j%2
        owners[lo:hi]=ids.index(r['object']);weight[lo:hi]=1/(len(ids)*counts[r['object']]*2*len(v))
        x={k:finite_mean(v[:,i]) for i,k in enumerate(POINT)}
        p=r['pose'];rot=p['penalty_deg'];sol=p['solved']
        x.update(rotation_failure_penalized=rot,rotation_solved=p['rotation_deg'],failure=float(not sol),acc5=float(sol and rot<=5),
                 acc10=float(sol and rot<=10),identity=r['identity_rotation_deg'],better_than_identity=float(sol and rot<r['identity_rotation_deg']),
                 inliers=p['inliers'])
        directions.append(x)
    ob={k:by_object(ids,pids,[x[k] for x in directions]) for k in SUMMARY}
    ob['object_p95']={o:pct95(a[owners==i,0],weight[owners==i]) for i,o in enumerate(ids)}
    macro={k:finite_mean(list(by.values())) for k,by in ob.items()};macro['p95']=pct95(a[:,0],weight)
    macro['failed_directions']=sum(not r['pose']['solved'] for r in records)
    macro['solved_directions']=len(records)-macro['failed_directions']
    overlap={}
    allpairs=[r for r in read(MANIFEST/'navi_pairs.json') if r['obj'] in ids and r['bin']==0]
    for label,lo,hi in [('low',0,1/3),('mid',1/3,2/3),('high',2/3,1.01)]:
        keep=np.array([lo<=r['overlap']<hi for r in records]);scope=[r for r in allpairs if lo<=r['crop']['overlap']<hi]
        overlap[label]=dict(eligible_pairs=int(keep.sum()/2),candidate_pairs=len(scope),metrics={})
        for k in ('aligned','pck','margin','rotation_failure_penalized','failure'):
            sub=by_object(ids,pids,common(np.array([x[k] for x in directions],float),keep))
            overlap[label]['metrics'][k]=finite_mean(list(sub.values()))
    report=dict(macro=macro,object_values=ob,overlap=overlap,undefined_margin_points=sum(r['missing_margin'] for r in records),
                pose_failure_reasons=dict(Counter(r['pose']['reason'] for r in records if not r['pose']['solved'])))
    save(d/'metrics.json',report)
    return report,records
def run():
    cfg=read(OUT/'protocol.json');ids=cfg['objects'];n=len(ids)
    assert n==31 and len(cfg['cohorts'])==29
    index=np.random.default_rng(0).integers(n,size=(10000,n));rng=np.random.default_rng(0)
    groups=[np.array([ids.index(o) for o in group]) for group in cfg['cohorts']]
    assert sorted(np.concatenate(groups).tolist())==list(range(n))
    cluster=rng.integers(len(groups),size=(10000,len(groups)))
    signs=np.random.default_rng(0).choice([-1.,1.],(100000,n))
    def paired(delta):
        v=np.asarray(delta,dtype=float)
        # A conditional metric may exclude subjects without any shared solved pair.
        draws=v[index]
        blocks=np.array([np.nansum(v[g]) for g in groups]);ns=np.array([np.isfinite(v[g]).sum() for g in groups])
        den=ns[cluster].sum(1);dist=blocks[cluster].sum(1)[den>0]/den[den>0]
        return dict(diff=float(np.nanmean(v)),ci=np.nanquantile(np.nanmean(draws,axis=1),[.025,.975]).tolist(),
                    cluster_ci=np.quantile(dist,[.025,.975]).tolist(),objects=int(np.isfinite(v).sum()),
                    below=int((v<0).sum()),above=int((v>0).sum()))
    vals={k:aggregate(cfg,k) for k in NAMES}
    contrasts={};tests=[]
    for ref in ('control','global','frozen'):
        A,ar=vals['local'];B,br=vals[ref];contrast={}
        for key in A['object_values']:
            delta=np.array([A['object_values'][key][o] for o in ids],dtype=float)-np.array([B['object_values'][key][o] for o in ids],dtype=float)
            contrast[key]=paired(delta)
            if ref!='frozen' and key in ('aligned','pck','rotation_failure_penalized'):
                p=float((1+np.count_nonzero(abs(signs@delta/n)>=abs(delta.mean())-1e-15))/(len(signs)+1))
                tests.append((p,ref,key));contrast[key]['sign_flip_p']=p
        both=[a['pose']['solved'] and b['pose']['solved'] for a,b in zip(ar,br)]
        delta=[a['pose']['penalty_deg']-b['pose']['penalty_deg'] if ok else None for a,b,ok in zip(ar,br,both)]
        v=by_object(ids,[r['object'] for r in ar[::2]],delta)
        contrast['rotation_common_solved']=dict(**paired(list(v.values())),directions=sum(both))
        contrast['p95_point_difference']=A['macro']['p95']-B['macro']['p95']
        contrasts[ref]=contrast
    adjusted=0.
    for i,(p,ref,k) in enumerate(sorted(tests)):
        adjusted=max(adjusted,min(1,p*(len(tests)-i)));contrasts[ref][k]['holm_p']=adjusted
    clocks=[read(OUT/k/'execution.json') for k in NAMES]
    save(OUT/'results.json',dict(models={k:v[0]['macro'] for k,v in vals.items()},local_minus=contrasts,
          coverage=vals['local'][0]['overlap'],counts=cfg['counts'],capture_components=len(groups),
          scoring_wall_s=max(r['end'] for r in clocks)-min(r['begin'] for r in clocks),lock_to_results_s=time.time()-cfg['frozen_at'],
          protocol_sha256=sha(OUT/'protocol.json'),original_seed0_decision='5/6; not revised',additional_updates=0,aloi_scored=False))
if __name__=='__main__':run()
