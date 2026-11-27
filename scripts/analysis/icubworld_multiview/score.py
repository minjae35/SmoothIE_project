"""Score all frozen readouts together using the one locked physical-object bootstrap."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from prepare import CATEGORIES

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "icubworld_multiview"
ROLES=('frozen','proposed','control','candidate')

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def window_stats(features):
    return [np.mean(1-(features[:-1]*features[1:]).sum(axis=1)),
            1-np.dot(features[0],features[-1]),
            np.linalg.norm(np.diff(features,n=3,axis=0),axis=-1).mean()]

def encode_readout(rows,role):
    categories=sorted(CATEGORIES)
    ids=[(cat,i) for cat in categories for i in (2,4,6,8,10)]
    hits=defaultdict(list)
    geom=defaultdict(list)
    points=defaultdict(list)
    trials=[]
    with np.load(OUT/f'{role}.npz') as bank:
        for query_visit in (0,1):
            ref=[(i,r) for i,r in enumerate(rows) if r['reference'] and r['visit']==1-query_visit]
            assert len(ref)==100 and [(r['category'],r['object_id']) for i,r in ref]==sorted((r['category'],r['object_id']) for i,r in ref)
            refs=np.stack([bank[str(i)] for i,r in ref])
            labels=np.array([r['category'] for i,r in ref])
            cats=np.stack([unit(refs[labels==c].mean(0)) for c in categories])
            for i,r in enumerate(rows):
                if r['reference'] or r['visit']!=query_visit:
                    continue
                cat,oid=r['category'],r['object_id']
                key=cat,oid
                arr=bank[str(i)].astype(float)
                query=arr[r['centers']]
                near=int(np.argmax(refs@unit(query.mean(0))))
                predicted=[categories[np.argmax((query@cats.T).mean(0))],str(labels[near])]
                hits[key].append([p==cat for p in predicted])
                points[key].append(query)
                if r['windows']:
                    geom[key].append(np.mean([window_stats(arr[w]) for w in r['windows']],axis=0))
                trials.append(dict(category=cat,object_id=oid,visit=query_visit,category_prediction=predicted[0],
                                   nearest_prediction=predicted[1],nearest_object=ref[near][1]['object_id']))
    assert all(len(hits[k])==len(points[k])==2 for k in ids)
    assert all(len(geom[k])==2 for k in ids), 'insufficient eligible geometry in one or more sessions'
    hits=np.stack([np.mean(hits[k],0) for k in ids])
    geom=np.stack([np.mean(geom[k],0) for k in ids])
    vectors=np.stack([np.concatenate(points[k]) for k in ids])
    flat=vectors.reshape(-1,768)
    eig=np.maximum(np.linalg.eigvalsh(np.cov(flat,rowvar=False)),0)
    p=eig[eig>0]/eig.sum()
    info={'effective_rank':float(np.exp(-p@np.log(p))),'variance':float(flat.var(0,ddof=1).mean()),
          'within_object_variance':float(vectors.var(1,ddof=1).mean())}
    return hits,geom,info,trials

def main():
    rows=json.loads((OUT/'manifest.json').read_text())
    rng=np.random.default_rng(0)
    draws=np.stack([rng.choice(np.arange(i*5,i*5+5),size=(10000,5)) for i in range(20)],axis=1).reshape(10000,100)
    def contrast(delta):
        ci=np.quantile(delta[draws].mean(axis=1),[.025,.975])
        return dict(delta=float(delta.mean()),ci95=ci.tolist())
    raw={k:encode_readout(rows,k) for k in ROLES}
    results={}
    measures=['adjacent','window_end','jerk']
    for k,(hits,geom,info,trials) in raw.items():
        ratios={m:val/raw['frozen'][2][m] for m,val in info.items()}
        results[k]=dict(category=float(hits[:,0].mean()),nearest=float(hits[:,1].mean()),
                        geometry=dict(zip(measures,geom.mean(0))),information=info,ratios_to_frozen=ratios,
                        partial_preservation_pass=all(v>=.90 for v in ratios.values()))
    comparisons={}
    for k in ROLES[:3]:
        for a,b in ((0,0),(1,1),(1,0)):
            key=f'candidate_{("category","nearest")[a]}_minus_{k}_{("category","nearest")[b]}'
            stat=contrast(raw['candidate'][0][:,a]-raw[k][0][:,b])
            comparisons[key]=dict(**stat,practical=stat['ci95'][0]>.01)
    g={m:contrast(raw['candidate'][1][:,j]-raw['control'][1][:,j]) for j,m in enumerate(measures)}
    payload=dict(models=results,comparisons=comparisons,geometry_paired=g,
                 primary_replication=comparisons['candidate_nearest_minus_control_nearest']['practical'],
                 strong_baseline_superiority=all(v['practical'] for k,v in comparisons.items() if k.startswith('candidate_nearest')),
                 temporal_jerk_smaller=g['jerk']['ci95'][1]<0,
                 independent_abo_angular_gate='not measurable',query_objects=100,reference_objects=100,
                 geometry_windows=sum(len(r['windows']) for r in rows),query_trials_per_model=200)
    with (OUT/'results.json').open('x') as f:json.dump(payload,f,indent=2)
    with (OUT/'predictions.json').open('x') as f:json.dump({k:raw[k][3] for k in ROLES},f)
    print(json.dumps(payload,indent=2))
if __name__=='__main__':
    main()
