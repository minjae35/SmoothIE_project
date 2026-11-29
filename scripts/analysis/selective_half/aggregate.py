"""Fixed-seed, unit-paired bootstrap using each archived endpoint's own estimand."""
from collections import defaultdict
from functools import lru_cache
from diagnostic import *
import csv
import numpy as np

@lru_cache(None)
def draws(n):
    return np.random.default_rng(0).integers(n,size=(10000,n))
def estimate(metric,values,weights=None):
    v=np.asarray(values,float)
    assert np.isfinite(v).all(),metric
    ix=draws(len(v))
    if metric=='category':
        rng=np.random.default_rng(0)
        groups=[np.flatnonzero(LABELS==s) for s in np.unique(LABELS)]
        sims=np.mean([v[rng.choice(g,size=(10000,len(g)))].mean(1) for g in groups],axis=0)
        return np.r_[np.mean([v[g].mean() for g in groups]),sims]
    if weights is None:return np.r_[v.mean(),v[ix].mean(1)]
    w=np.array(weights)
    return np.r_[np.average(v,weights=w),(v*w)[ix].sum(1)/w[ix].sum(1)]

def empirical_tail(groups,archived):
    # Invert each unit-resampled weighted empirical CDF, keeping all samples in each drawn unit.
    ids=sorted(groups);n=len(ids)
    y=np.unique(np.concatenate([a for g in groups.values() for a in g]))
    cdf=np.empty((len(y),n),dtype='d')
    for j,k in enumerate(ids):
        arrays=groups[k];v=np.concatenate(arrays)
        w=np.concatenate([np.full(len(a),1/(len(arrays)*len(a))) for a in arrays])
        order=np.argsort(v)
        cdf[:,j]=np.r_[0,np.cumsum(w[order])][np.searchsorted(v[order],y,side='right')]
    ix=draws(n)
    multiplicity=np.zeros((len(ix)+1,n),dtype='i2')
    multiplicity[0]=1
    for j in range(n):multiplicity[1:,j]=np.count_nonzero(ix==j,axis=1)
    lo=np.zeros(len(multiplicity),dtype='i4');hi=np.full_like(lo,len(y)-1)
    while np.any(lo<hi):
        mid=(lo+hi)//2
        below=(cdf[mid]*multiplicity).sum(1)<.95*n
        lo=np.where(below,mid+1,lo);hi=np.where(below,hi,mid)
    np.testing.assert_allclose(y[lo[0]],archived,atol=1e-5,rtol=0)
    return np.r_[archived,y[lo[1:]].astype('d')]

def measurements(name,level):
    arm,seed=name.split('_') if name!='frozen' else ('frozen','0')
    seed=int(seed)
    half=level=='half';raw=OUT/name if half else orig(seed)/arm
    syn=raw if half or seed==0 else OUT/('full_'+name)
    nav=(OUT/'navi'/name if half else (orig(seed)/'navi' if seed else AN/'navi_external_seed0')/arm)
    patch=(OUT/'patch'/name if half else (orig(seed)/'patch' if seed else AN/'core50_patch_retrieval')/arm)
    dav=(OUT/'davis' if half else AN/'selective_davis')/'scores'/name
    stored=read(syn/'development.json')
    o=stored['objects']['all']
    m={}
    for k,src in [('syn_d5','d2_5'),('syn_pck','pck'),('syn_mrr','mrr'),('syn_margin','margin')]:
        m[k]=estimate(k,[o[i][src] for i in sorted(o) if src in o[i]])
    groups=defaultdict(list)
    with np.load(syn/'synthetic_points.npz') as f:data=f['metrics'][:,0]
    offset=0
    for uid,_,_,_,angle,n in read(syn/'synthetic_pairs.json'):
        if angle==5 and n:groups[uid].append(data[offset:offset+n])
        offset+=n
    assert offset==len(data)
    m['syn_p95']=empirical_tail(groups,stored['primary']['p95'])
    nv=read(nav/'metrics.json');ob=nv['object_values']
    for k in ['aligned','pck','margin','mrr','rotation_failure_penalized','rotation_solved','failure','acc5','acc10','endpoint_px']:
        m['nav_'+k]=estimate(k,[ob[k][i] for i in sorted(ob[k])])
    dirs=read(nav/'directions.json');groups=defaultdict(list)
    with np.load(nav/'points.npz') as f:
        vals=f['values'][:,0];ofs=f['offsets']
        for j,r in enumerate(dirs):groups[r['object']].append(vals[ofs[j]:ofs[j+1]])
    m['nav_p95']=empirical_tail(groups,nv['macro']['p95'])
    scores=read(raw/'real_scores.json')
    m['category']=estimate('category',scores['category_by_family'])
    m['view_mae']=estimate('view_mae',scores['pose_mae_by_family'])
    for k,v in read(OUT/'trajectory'/('half' if half else 'full')/(name+'.json')).items():
        m[k]=estimate(k,[v[i] for i in sorted(v)])
    co=scores['core'];pa=read(patch/'result.json')['per_object']
    assert sorted(co)==sorted(pa)
    for method,table in [('pool',co),('patch',pa)]:
        for k,src in [('map','mAP'),('r1','recall_at_1')]:
            m[method+'_'+k]=estimate(k,[table[i][src] for i in sorted(table)])
    ss=[read(dav/(s+'.json')) for s in DAVIS]
    obj=np.array([len(s['ids']) for s in ss])
    jf=np.stack([np.asarray(s['object_means']).mean(0) for s in ss]);assert obj.sum()==61
    for k,v in [('J',jf[:,0]),('F',jf[:,1]),('JF',jf.mean(1))]:m[k]=estimate(k,v,obj)
    return m

def summary(a):
    return dict(point=float(a[0]),ci95=np.quantile(a[1:],[.025,.975]).tolist())
def main():
    if (OUT/'redistribution.json').exists():
        while not (OUT/'patch_extra_1.json').exists():time.sleep(1)
    t=time.time()
    global LABELS,DAVIS
    lock=read(OUT/'dev_lock.json');LABELS=np.array([r['product_type'] for r in lock['cat']])
    DAVIS=list(read(OUT/'davis/protocol.json')['sequences'])
    series={};absolute={};contrasts={}
    specs=[('frozen','full')]+[(f'{a}_{s}',z) for s in range(3) for a in ARMS for z in ['half','full']]
    for name,l in specs:
        series[l,name]=measurements(name,l)
        absolute[l+'_'+name]={k:float(v[0]) for k,v in series[l,name].items()}
    metrics=list(series['full','frozen'])
    original=read(AN/'selective_replication/results.json')['by_seed']
    olddavis=read(AN/'selective_davis/results.json')['models']
    for s in range(3):
        for a in (*ARMS,'frozen'):
            k='frozen' if a=='frozen' else f'{a}_{s}'
            v=series['full',k]
            for x,y in [('nav_pck','pck'),('category','category'),('pool_map','pool_map'),('patch_map','patch_map'),('nav_aligned','aligned'),('view_mae','view_mae')]:
                np.testing.assert_allclose(v[x][0],original[str(s)][a][y],rtol=0,atol=1e-10)
            np.testing.assert_allclose(v['JF'][0],olddavis[k]['JF'],rtol=0,atol=1e-10)
    mean_sd={}
    for level in ('half','full'):
        for arm in ARMS:
            vv=[series[level,f'{arm}_{s}'] for s in range(3)]
            mean_sd[level+'_'+arm]={k:dict(mean=np.mean([v[k][0] for v in vv]),sd=np.std([v[k][0] for v in vv],ddof=1)) for k in metrics}
    def compare(tag,terms):
        result={}
        for k in metrics:
            diffs=[]
            for s in range(3):
                diffs.append(sum(sign*series[l,('frozen' if a=='frozen' else f'{a}_{s}')][k] for sign,l,a in terms))
            result[k]={str(s):summary(d) for s,d in enumerate(diffs)}
            result[k]['average']=dict(**summary(np.mean(diffs,axis=0)),seed_sd=np.std([d[0] for d in diffs],ddof=1))
        contrasts[tag]=result
    for a in ARMS:
        compare('half_minus_full_'+a,[(1,'half',a),(-1,'full',a)])
        for l in ('full','half'):
            compare(l+'_'+a+'_minus_frozen',[(1,l,a),(-1,'full','frozen')])
    for ref in ('control','global'):
        for l in ('full','half'):
            compare(l+'_local_minus_'+ref,[(1,l,'local'),(-1,l,ref)])
        compare('gap_change_local_minus_'+ref,[(1,'half','local'),(-1,'half',ref),(-1,'full','local'),(1,'full',ref)])
    starts=[];ends=[];stage={}
    for task in ('real','syn','navi','davis','patch'):
        clocks=[read(OUT/f'{task}_{w}.json') for w in range(2)]
        stage[task]=[v['end']-v['begin'] for v in clocks]
        starts+= [v['begin'] for v in clocks];ends+= [v['end'] for v in clocks]
    if (OUT/'redistribution.json').exists():
        extra=read(OUT/'patch_extra_1.json');ends.append(extra['end']);stage['patch'][1]+=extra['end']-extra['begin']
    ends.append(read(OUT/'davis/metrics_finished.json')['end'])
    cfg=read(OUT/'protocol.json');dv=read(AN/'selective_davis/protocol.json')
    for k,h in cfg['source_hash'].items():assert sha(Path(dv['paths'][k]))==h
    for k,h in cfg['mixed_hash'].items():assert sha(OUT/k/'checkpoint.pt')==h
    now=time.time()
    write(OUT/'results.json',dict(by_endpoint=absolute,mean_sd=mean_sd,comparisons=contrasts,protocol_sha=sha(OUT/'protocol.json'),
        evaluation_wall_s=max(ends)-min(starts),start_to_statistics_s=now-min(starts),statistic_compute_s=now-t,
        per_worker_stage_seconds=stage,training_updates=0,aloi_opened=False,seed0_gate='5/6 unchanged'))
if __name__=='__main__':main()
