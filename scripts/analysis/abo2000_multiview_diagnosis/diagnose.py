"""Read out the two cached frozen representations. All diagnostic choices in protocol.txt."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "abo2000_multiview_diagnosis"
ABO = OUT.parent/'abo_only_2000'
ROLES = ('control','candidate')
def read(p):
    return json.loads(p.read_text())

def unit(a):
    return a / np.linalg.norm(a,axis=-1,keepdims=True)

def readout(fit, view, train_labels, classes, target):
    prototypes = np.stack([unit(fit[train_labels==c].mean(axis=0)) for c in classes])
    perview = view @ prototypes.T
    score = perview.mean(axis=1)
    row = np.arange(len(target))
    pred = score.argmax(axis=1)
    wrong = score.copy()
    wrong[row,target] = -np.inf
    rival = wrong.argmax(axis=1)
    correct_score = score[row,target]
    wrong_score = score[row,rival]
    query = unit(view.mean(axis=1))
    probe = LogisticRegression(C=1., solver='lbfgs', max_iter=1000, tol=1e-4, random_state=0)
    probe.fit(fit,train_labels)
    assert (probe.classes_==classes).all() and probe.n_iter_.max()<1000
    knn = train_labels[(query @ fit.T).argmax(axis=1)]
    view_hit = perview.argmax(axis=2)==target[:,None]
    metrics = {'prototype':pred==target, 'true':correct_score, 'wrong':wrong_score,
               'margin':correct_score-wrong_score,'single':view_hit.mean(axis=1),
               'median_pool':np.median(perview,axis=1).argmax(axis=1)==target, 'any_view':view_hit.any(axis=1),'all_views':view_hit.all(axis=1),
               'aggregation_gain':(pred==target).astype(float)-view_hit.mean(axis=1),
               'linear':probe.predict(query)==classes[target], 'nearest':knn==classes[target],
               'view_resultant_length':np.linalg.norm(view.mean(axis=1),axis=1)}
    return metrics, score, pred, rival

def main():
    if (OUT/'report.json').exists():
        raise FileExistsError('diagnosis already complete')
    features=np.load(OUT/'features.npz')
    labels=features['dev_labels']
    ids=features['dev_ids']
    train_labels=features['fit_labels']
    classes=np.unique(train_labels)
    target=np.searchsorted(classes,labels)
    groups=[np.flatnonzero(labels==c) for c in np.unique(labels)]
    rng=np.random.default_rng(0)
    draws=[rng.choice(g,size=(10000,len(g))) for g in groups]
    def describe(values):
        values=np.asarray(values,dtype=float)
        macro=np.mean([values[g].mean() for g in groups])
        boot=np.mean([values[g].mean(axis=1) for g in draws],axis=0)
        return {'macro':float(macro),'macro_ci95':np.quantile(boot,[.025,.975]).tolist(),'family_equal':float(values.mean())}

    metrics,scores,pred,rival={},{},{},{}
    for role in ROLES:
        metrics[role],scores[role],pred[role],rival[role]=readout(
            features[role+'_fit'],features[role+'_dev'],train_labels,classes,target)
        matched=metrics[role]['prototype']
        published=read(ABO/'report.json')['multiview']['category_balanced'][role]
        assert abs(describe(matched)['macro']-published)<1e-10
    c,a=ROLES
    rows=np.arange(len(ids))
    for k in ROLES:
        metrics[k]['control_rival_margin']=scores[k][rows,target]-scores[k][rows,rival[c]]
    tgt=features['control_fit'].astype(np.float64)
    control_prototypes=np.stack([unit(tgt[train_labels==k].mean(axis=0)) for k in classes])
    dev_teacher=unit(features['control_dev'].mean(axis=1))
    for name in ROLES:
        fit=features[name+'_fit'].astype(np.float64)
        x=fit-fit.mean(axis=0)
        xtx=x.T@x
        lam=0.01*np.trace(xtx)/xtx.shape[0]
        xtx.flat[::xtx.shape[0]+1]+=lam
        transform=np.linalg.solve(xtx,x.T@(tgt-tgt.mean(axis=0)))
        query=unit(features[name+'_dev'].mean(axis=1))
        projected=unit((query-fit.mean(axis=0))@transform+tgt.mean(axis=0))
        metrics[name]['recovered_control']=(projected@control_prototypes.T).argmax(axis=1)==target
        mapped_fit=unit(x@transform+tgt.mean(axis=0))
        mapped_prototypes=np.stack([unit(mapped_fit[train_labels==k].mean(axis=0)) for k in classes])
        metrics[name]['recovered_own_prototypes']=(projected@mapped_prototypes.T).argmax(axis=1)==target
        metrics[name]['recovered_cosine']=(projected*dev_teacher).sum(axis=1)
    diff={k:metrics[a][k].astype(float)-metrics[c][k].astype(float) for k in metrics[c]}
    summary={k:{**{s:describe(metrics[s][k]) for s in ROLES},'difference':describe(v)} for k,v in diff.items()}
    alternatives={}
    for k in ['median_pool','recovered_control']:
        alternatives[k]={s:describe(metrics[s][k].astype(float)-metrics[s]['prototype'].astype(float)) for s in ROLES}
        alternatives[k]['gap_change']=describe(diff[k]-diff['prototype'])
    geometry={s:read(ABO/(s+'_eval_step2000.json'))['families'] for s in ROLES}
    geo_improve={k:np.array([geometry[c][i][k]-geometry[a][i][k] for i in ids]) for k in ('paired','excess','jerk')}
    relation={k:float(spearmanr(x,diff['margin']).statistic) for k,x in geo_improve.items()}
    per_family=[]
    for i in rows:
        rec={'family':ids[i],'category':labels[i]}
        for s in ROLES:
            rec.update({s+'_'+key:float(v[i]) for key,v in metrics[s].items()})
            rec[s+'_prediction']=classes[pred[s][i]]
            rec[s+'_rival']=classes[rival[s][i]]
        rec['margin_change']=float(diff['margin'][i])
        rec.update({k+'_improvement':float(v[i]) for k,v in geo_improve.items()})
        per_family.append(rec)
    with (OUT/'families.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(per_family[0]))
        writer.writeheader()
        writer.writerows(per_family)
    by_class={}
    for g in groups:
        by_class[labels[g[0]]]={'n':len(g),'fit':int(np.sum(train_labels==labels[g[0]])),
                                'control_correct':int(metrics[c]['prototype'][g].sum()),'candidate_correct':int(metrics[a]['prototype'][g].sum()),
                                'margin_delta':float(diff['margin'][g].mean())}
    logs={}
    for s in ROLES:
        history=[json.loads(l) for l in (ABO/(s+'_history.jsonl')).read_text().splitlines()]
        vals=[l['gradients']['cosine'] for l in history if l['gradients'] and l['gradients']['cosine'] is not None]
        logs[s]={'steps':len(history),'H_active':sum(l['preservation']['H']>0 for l in history),
                 'projection_fired':sum(l['projection']['fired'] for l in history),'gradient_cosine_n':len(vals)}
        if vals:
            logs[s].update(gradient_cosine_median=float(np.median(vals)),gradient_cosine_negative=int(np.sum(np.array(vals)<0)))
    outcomes=diff['prototype']
    result={'scope':'ABO internal development, exploratory; 32 former confirmation families remain training data',
            'summary':summary,'paired_changes_from_prototype':alternatives,'by_category':by_class,'correct_to_wrong':int(sum(outcomes==-1)),'wrong_to_correct':int(sum(outcomes==1)),
            'dev_families':len(ids),'fit_families':len(train_labels),'fit_categories':len(classes),
            'families_margin_narrowed':int(sum(diff['margin']<0)),'smoothness_gain_vs_margin_change_spearman':relation,'training_log':logs}
    with (OUT/'report.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print('Wrote family-level and aggregate results')
if __name__=='__main__':
    main()
