from common import *
from analyze_core50_trajectory import load_frame
from readout_data import list_sequences
from smoothie.data.core50 import assert_development,development_protocol
from cache_anchor_motion import retrieval_by_object

def bootstrap(values,groups):
    rng=np.random.default_rng(0)
    diffs={}
    for name in ('control','raw_control','raw_candidate','proposed'):
        diffs['candidate_minus_'+name]=values['candidate']-values[name]
    diffs['control_map_effect']=values['control']-values['raw_control']
    diffs['map_interaction']=(values['candidate']-values['raw_candidate'])-diffs['control_map_effect']
    draws=[rng.choice(g,size=(10000,len(g))) for g in groups]
    def point(x):
        return float(np.mean([x[g].mean() for g in groups]))
    def interval(x):
        dist=np.mean([x[draw].mean(1) for draw in draws],axis=0)
        return {'point':point(x),'ci95':np.quantile(dist,[.025,.975]).tolist(),'lower95_one_sided':float(np.quantile(dist,.05))}
    return {'means':{k:point(v) for k,v in values.items()},'contrasts':{k:interval(v) for k,v in diffs.items()}}

def multiview():
    f=np.load(OUT/'fit.npz')
    old=np.load(OLD/'features.npz')
    assert np.array_equal(f['families'],old['fit_ids'])
    fit_labels=old['fit_labels']
    cats=np.unique(fit_labels)
    labels=old['dev_labels']
    saved=read(AN/'instance_aware/multiview_exploratory.json')
    assert list(old['dev_ids'])==saved['families_order'] and len(labels)==62
    preds={'proposed':np.array(saved['predictions']['proposed'])}
    nn={}
    ends=f['ends']
    for role in ROLES:
        full=f[role]
        for mapped in (False,True):
            name=role if mapped else 'raw_'+role
            if mapped:
                fit=apply_map(full,role)
                means=unit(np.stack([fit[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
                dev=apply_map(old[role+'_dev'],role)
            else:
                means=old[role+'_fit']
                dev=old[role+'_dev']
            prototypes=np.stack([unit(means[fit_labels==c].mean(0)) for c in cats])
            preds[name]=cats[(dev@prototypes.T).mean(1).argmax(1)]
            nn[name]=fit_labels[(unit(dev.mean(1))@means.T).argmax(1)]
    groups=[np.flatnonzero(labels==c) for c in np.unique(labels)]
    res=bootstrap({k:(v==labels).astype(float) for k,v in preds.items()},groups)
    res['nearest_exploratory']={k:float(np.mean([np.mean(v[g]==labels[g]) for g in groups])) for k,v in nn.items()}
    prior=read(OLD/'report.json')['summary']
    for role in ROLES:
        assert abs(res['means']['raw_'+role]-prior['prototype'][role]['macro'])<1e-10
        assert abs(res['nearest_exploratory']['raw_'+role]-prior['nearest'][role]['macro'])<1e-10
    res['families']=[{'id':str(i),'label':str(l),**{k:str(v[t]) for k,v in preds.items()}} for t,(i,l) in enumerate(zip(old['dev_ids'],labels))]
    write(OUT/'multiview.json',res)

def retrieval():
    assert_development(development_protocol())
    seq=list_sequences()
    paths=[]; rows=[]
    for s in seq:
        for p in s['paths']:
            paths.append(p)
            rows.append({'frame':f"s{s['session']}/{s['object_id']}/{p.stem}",'object_id':s['object_id'],'category':s['category'],'session':s['session']})
    assert len(seq)==45 and len(rows)==13491
    banks=encode(paths,load_frame,[*ROLES,'proposed'])
    scores={}
    def score(v):
        return retrieval_by_object({r['frame']:z for r,z in zip(rows,v)},rows)
    for role in ROLES:
        scores['raw_'+role]=score(banks[role])
        scores[role]=score(apply_map(banks[role],role))
    scores['proposed']=score(banks['proposed'])
    keys=sorted(scores['proposed'])
    assert len(keys)==15
    res={m:bootstrap({k:np.array([v[i][m] for i in keys]) for k,v in scores.items()},[np.arange(15)]) for m in ('mAP','recall_at_1')}
    old=read(ABO/'report.json')['retrieval']['means']
    for m in ('mAP','recall_at_1'):
        for role in [*ROLES,'proposed']:
            name='raw_'+role if role in ROLES else role
            if abs(res[m]['means'][name]-old[role][m])>1e-4:
                raise ValueError((name,m,res[m]['means'][name],old[role][m]))
    res['frozen_reference']=old['frozen']
    res['per_object']=scores
    write(OUT/'retrieval.json',res)

if __name__=='__main__':
    multiview()
    retrieval()
