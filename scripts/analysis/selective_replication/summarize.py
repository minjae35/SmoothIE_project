"""Aggregate the three matched training seeds on the original evaluation units."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
AN=ROOT/'outputs/smoothie_analysis'
OUT=AN/'selective_replication'
ARM=('control','local','global')
REF=('control','global','frozen')
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=1,allow_nan=False))
    tmp.replace(p)
def locations(seed):
    if seed==0:
        return AN/'selective_seed0',AN/'navi_external_seed0',AN/'core50_patch_retrieval'
    r=OUT/f'seed{seed}'
    return r,r/'navi',r/'patch'
def observation(seed,arm,meta,nids):
    r,n,p=locations(seed if arm!='frozen' else 0)
    nv=read(n/arm/'metrics.json')
    rl=read(r/arm/'real_scores.json')
    pt=read(p/arm/'result.json')
    ids=sorted(rl['core'])
    assert ids==sorted(pt['per_object']) and len(ids)==15 and pt['pairs']==13479007
    vec={k:np.array([v[i] for i in nids],float) for k,v in nv['object_values'].items()}
    vec.update(category=np.array(rl['category_by_family'],float),view_mae=np.array(rl['pose_mae_by_family'],float))
    values={**nv['macro'],'category':rl['macro_category'],'view_mae':rl['pose_mae']}
    for key,score in [('map','mAP'),('r1','recall_at_1')]:
        for method,obj in [('pool',rl['core']),('patch',pt['per_object'])]:
            col=method+'_'+key
            vec[col]=np.array([obj[i][score] for i in ids])
            values[col]=float(vec[col].mean())
            archived=rl['core_'+key] if method=='pool' else pt[score]
            np.testing.assert_allclose(values[col],archived,atol=1e-12,rtol=0)
        col='gain_'+key
        vec[col]=vec['patch_'+key]-vec['pool_'+key]
        values[col]=float(vec[col].mean())
    return vec,values,ids

class Pairing:
    def __init__(self,cfg,meta):
        ids=cfg['objects']
        self.clusters=[np.array([ids.index(k) for k in c]) for c in cfg['cohorts']]
        self.blocks=self.draw(len(self.clusters))
        self.signs=np.random.default_rng(0).choice([-1.,1.],(100000,len(ids)))
        labels=np.array([r['product_type'] for r in meta['cat']])
        self.strata=[np.flatnonzero(labels==c) for c in np.unique(labels)]
        rng=np.random.default_rng(0)
        self.stratified=[rng.choice(g,size=(10000,len(g)),replace=True) for g in self.strata]
        self.indices={n:self.draw(n) for n in (31,64,15)}
    @staticmethod
    def draw(n):
        return np.random.default_rng(0).integers(n,size=(10000,n))
    def contrast(self,k,v):
        # The original ABO endpoint weights categories equally, then families.
        if k=='category':
            mean=np.mean([v[g].mean() for g in self.strata])
            draws=np.mean([v[ix].mean(1) for ix in self.stratified],axis=0)
        else:
            mean=v.mean()
            draws=v[self.indices[len(v)]].mean(1)
        res=dict(difference=float(mean),ci95=np.quantile(draws,[.025,.975]).tolist(),
                 positive=int((v>0).sum()),negative=int((v<0).sum()),tied=int((v==0).sum()),units=len(v))
        if len(v)==31:
            sums=np.array([v[g].sum() for g in self.clusters])
            sizes=np.array([len(g) for g in self.clusters])
            cr=sums[self.blocks].sum(1)/sizes[self.blocks].sum(1)
            res['capture_ci95']=np.quantile(cr,[.025,.975]).tolist()
        return res
    def contrasts(self,units):
        out={};tests=[]
        for other in REF:
            d=out[other]={}
            for k,v in units['local'].items():
                delta=v-units[other][k]
                d[k]=self.contrast(k,delta)
                if other in ('control','global') and k in ('aligned','pck','rotation_failure_penalized'):
                    p=float((1+np.count_nonzero(abs(self.signs@delta/len(delta))>=abs(delta.mean())-1e-15))/(len(self.signs)+1))
                    tests.append((p,other,k));d[k]['sign_flip_p']=p
        bound=0
        for j,(p,ref,k) in enumerate(sorted(tests)):
            bound=max(bound,min(1,p*(len(tests)-j)))
            out[ref][k]['holm_p']=bound
        return out

def verify_and_time():
    stages={};train=[];evals=[];summaries={};initials=[]
    base=read(AN/'selective_seed0/control/effective_config.json')
    rule=read(OUT/'protocol.json')
    for path,expected in rule['hashes'].items():
        assert sha(ROOT/path)==expected,path
    for seed in (1,2):
        r,n,p=locations(seed);record=read(r/'training_inputs.json')
        initials.append(record['initial'])
        assert len(record['batch_hashes'])==32 and record['local']==rule['local'] and record['global_coefficient']==rule['global_coefficient']
        stages[seed]={'train':{},'eval':{}}
        for arm in ARM:
            done=read(r/arm/'finished.json')
            assert done['initial']==record['initial'] and done['step']==10000
            cfg=read(r/arm/'effective_config.json')
            assert cfg=={**base,'seed':seed,'initial':record['initial']}
            steps=[json.loads(l)['step'] for l in (r/arm/'log.jsonl').read_text().splitlines()]
            assert steps==list(range(100,10001,100))
            stages[seed]['train'][arm]=done['wall_s']
            train.append((done['begin'],done['end']))
        for task in ('real','navi','patch'):
            clk=read(r/f'{task}_time.json')
            assert all(clk['weights'][a]==sha(r/a/'checkpoint.pt') for a in ARM)
            stages[seed]['eval'][task]=clk['end']-clk['begin']
            evals.append((clk['begin'],clk['end']))
        summaries[seed]={a:sha(r/a/'checkpoint.pt') for a in ARM}
        for arm in ARM:
            assert read(n/arm/'execution.json')['protocol_sha256']==sha(n/'protocol.json')
            assert read(p/arm/'result.json')['protocol_sha256']==sha(p/'protocol.json')
    assert len(set([base['initial'],*initials]))==3
    span=lambda intervals:max(b for a,b in intervals)-min(a for a,b in intervals)
    def union(intervals):
        end=-float('inf');seconds=0
        for a,b in sorted(intervals):
            seconds+=max(0,b-max(end,a))
            end=max(b,end)
        return seconds
    timing=dict(by_seed_s=stages,train_span_s=span(train),evaluation_span_s=span(evals),
                training_active_s=union(train),eval_active_s=union(evals),
                actual_train_eval_overlap_s=union(train)+union(evals)-union(train+evals),end_to_end_scoring_s=span(train+evals))
    return timing,summaries

def main():
    t0=time.time()
    meta=read(AN/'selective_seed0/dev_lock.json');cfg=read(AN/'navi_external_seed0/protocol.json')
    engine=Pairing(cfg,meta);series={};scores={};paired={}
    for seed in (0,1,2):
        series[seed]={};scores[seed]={}
        for arm in (*ARM,'frozen'):
            vec,scalar,core_ids=observation(seed,arm,meta,cfg['objects'])
            for k,v in vec.items():
                avg=np.mean([v[s].mean() for s in engine.strata]) if k=='category' else v.mean()
                np.testing.assert_allclose(avg,scalar[k],atol=1e-10,rtol=0)
            series[seed][arm]=vec;scores[seed][arm]=scalar
        paired[seed]=engine.contrasts(series[seed])
    # Verify exact recovery of seed-0 paired NAVI and CORe50 results.
    nv0=read(AN/'navi_external_seed0/results.json')['local_minus']
    pc0=read(AN/'core50_patch_retrieval/summary.json')['local_contrasts']
    for ref in REF:
        for k in ('aligned','pck','rotation_failure_penalized'):
            np.testing.assert_allclose(paired[0][ref][k]['ci95'],nv0[ref][k]['ci'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(paired[0][ref]['patch_map']['ci95'],pc0['local_minus_'+ref]['mAP']['patch']['ci95'],atol=1e-12,rtol=0)
    averaged={a:{k:np.mean([series[s][a][k] for s in series],axis=0) for k in series[0][a]} for a in series[0]}
    combined=engine.contrasts(averaged)
    avg_sd={}
    for arm in series[0]:
        avg_sd[arm]={}
        for k in scores[0][arm]:
            v=[scores[s][arm][k] for s in (0,1,2)]
            avg_sd[arm][k]=dict(mean=float(np.mean(v)),sample_sd=float(np.std(v,ddof=1)))
    for ref,cs in combined.items():
        for k,d in cs.items():
            delta=[paired[s][ref][k]['difference'] for s in (0,1,2)]
            d['seed_differences']=delta
            d['seed_difference_sd']=float(np.std(delta,ddof=1))
            np.testing.assert_allclose(np.mean(delta),d['difference'],atol=1e-12,rtol=0)
    timing,weights=verify_and_time()
    timing['paired_aggregation_s']=time.time()-t0
    save(OUT/'results.json',dict(by_seed=scores,mean_sd=avg_sd,paired_by_seed=paired,paired_three_seed_mean=combined,
         timing=timing,checkpoint_hashes=weights,core50_object_ids=core_ids,protocol_sha256=sha(OUT/'protocol.json'),
         original_decision='5/6 unchanged',frozen='one fixed seed-0 reference reused',
         new_updates=60000,additional_datasets=[],aloi_scored=False))
if __name__=='__main__':
    main()
