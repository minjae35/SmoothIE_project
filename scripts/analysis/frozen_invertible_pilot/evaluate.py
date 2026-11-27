from pilot import *
from cache_anchor_motion import choose_families, family_rows, load_pair_table, retrieval_by_object
from eval_predictability import stack_cache
from eval_instance_aware_retrieval import geometry_gate
from pilot_second_order import collect_windows
from train_instance_aware import (LOW,HIGH,score_candidate,family_scores,window_scores,window_vector,
                                 log_speed_jerk,structure_report,column)
from readout_data import list_sequences
from smoothie.data.core50 import assert_development,development_protocol

def normalized(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def measure(model, arr):
    shape=arr.shape
    data=arr.astype(np.float32,copy=False).reshape(-1,768)
    assert np.max(abs(np.linalg.norm(data,axis=-1)-1))<2e-6
    peaks=defaultdict(float)
    out=np.empty_like(data)
    device=next(model.parameters()).device
    torch.manual_seed(0)
    with torch.inference_mode():
        for start in range(0,len(data),1024):
            x=torch.from_numpy(data[start:start+1024]).to(device)
            y=model(x)
            inv=model(y,inverse=True)
            assert torch.isfinite(y).all() and torch.isfinite(inv).all()
            for name,values in [('roundtrip',(x-inv).norm(dim=-1)),('norm',(y.norm(dim=-1)-x.norm(dim=-1)).abs()),
                                ('displacement',(y-x).norm(dim=-1))]:
                peaks[name]=max(peaks[name],values.max().item())
            if start==0:
                noise=1e-4*torch.nn.functional.normalize(torch.randn_like(x),dim=-1)
                for name,z,back in [('forward_gain',x,False),('inverse_gain',y,True)]:
                    gain=(model(z+noise,inverse=back)-model(z,inverse=back)).norm(dim=-1)/((z+noise)-z).norm(dim=-1)
                    peaks[name]=gain.max().item()
            out[start:start+len(x)]=y.cpu().numpy()
    peaks['passed']=(peaks['roundtrip']<=2e-6 and peaks['norm']<=2e-6 and peaks['displacement']<=2*math.sin(.125)+2e-6 and max(peaks['forward_gain'],peaks['inverse_gain'])<=4)
    return out.reshape(shape),dict(peaks)

def functional(values,groups,margin,higher=True):
    # Same sampled units for every model/reference; category-equal weights if stratified.
    rng=np.random.default_rng(0)
    draws=[rng.choice(g,size=(10000,len(g))) for g in groups]
    means={k:float(np.mean([v[g].mean() for g in groups])) for k,v in values.items()}
    result={}
    for ref,v in values.items():
        if ref=='candidate':continue
        d=values['candidate']-v
        dist=np.mean([d[draw].mean(1) for draw in draws],axis=0)
        a,lo,hi,b=np.quantile(dist,[.025,.05,.95,.975])
        kept=lo>-margin if higher else hi<margin
        lost=hi<-margin if higher else lo>margin
        result[ref]=dict(point=means['candidate']-means[ref],ci95=[a,b],lower95=lo,upper95=hi,
                         status='retained' if kept else 'lost' if lost else 'unconfirmed')
    return dict(means=means,versus=result)

def geometry(rows,bank,prop):
    spins=[r['spin_id'] for r in rows]
    pairs=load_pair_table(set(spins))
    wins=collect_windows(rows,pairs,LOW,HIGH)
    assert len(wins)==1199
    def table(a):return {(s,j):a[i,j] for i,s in enumerate(spins) for j in range(72)}
    ref=table(prop)
    frozen=table(bank['frozen'])
    scores={}
    for k,v in bank.items():
        t=table(v)
        base=score_candidate(ref,v,frozen,rows,pairs,LOW,HIGH,wins,spins)
        fam=family_scores(ref,t,wins,lambda _:True)
        angles=defaultdict(list)
        baseline=defaultdict(list)
        for w in wins:
            pt=window_vector(t,w)
            a,b=window_scores(pt),window_scores(window_vector(ref,w))
            if a is None or b is None or log_speed_jerk(pt) is None:continue
            angles[w['family']].append(a['alpha_coarse'])
            baseline[w['family']].append(b['alpha_coarse'])
        def turning(x):
            means=[np.mean(q) for q in x.values()]
            return np.mean(means),np.quantile(means,.9)
        avg,p90=turning(angles)
        avg0,p900=turning(baseline)
        def d5(t):
            s=structure_report(t,rows,pairs,LOW,HIGH)
            return np.mean(list(column(s['distances'],'d5').values()))
        d,f=d5(t),d5(frozen)
        scores[k]=dict(base=base,families=fam,preservation=base['preservation'],
                       turning=dict(mean=avg,p90=p90,proposed_mean=avg0,proposed_p90=p900,passed=(avg<=avg0+2 and p90<=p900+2)),
                       d5_versus_frozen=dict(point=d,frozen=f,passed=d<=.95*f))
    return {'gate':geometry_gate(scores['candidate'],scores['control']),'models':scores}

def categories(dev,fit,rows,ends):
    old=np.load(AN/'abo2000_multiview_diagnosis/features.npz')
    labels=old['fit_labels']
    cls=np.unique(labels)
    locked=read(AN/'instance_aware/multiview_lock.json')['eval']
    truth=old['dev_labels']
    assert [r['product_type'] for r in locked]==truth.tolist() and len(cls)==51 and len(locked)==62
    ix={r['spin_id']:i for i,r in enumerate(rows)}
    assert [r['family'] for r in locked]==list(old['dev_ids'])
    preds=defaultdict(dict)
    for role,bank in dev.items():
        q=np.stack([bank[ix[r['spin_id']],r['views']] for r in locked])
        means=normalized(np.stack([fit[role][a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
        protos=np.stack([normalized(means[labels==c].mean(0)) for c in cls])
        preds['category'][role]=cls[(q@protos.T).mean(1).argmax(1)]
        preds['nearest'][role]=labels[(normalized(q.mean(1))@means.T).argmax(1)]
    groups=[np.flatnonzero(truth==c) for c in np.unique(truth)]
    return dict(metrics={m:functional({k:(a==truth).astype(float) for k,a in v.items()},groups,.01) for m,v in preds.items()},
                truth=truth,families=old['dev_ids'],predictions=preds)

def viewpoint(banks,rows):
    catalog=read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']
    passed={r['spin_id']:set(map(int,r['passed'])) for r in catalog}
    errors=defaultdict(list)
    count=0
    for i,r in enumerate(rows):
        ps=passed[r['spin_id']]
        g=[j for j in range(0,72,6) if j in ps]
        q=[j for j in range(0,72,2) if j%6 and j in ps and j-j%6 in g and (j-j%6+6)%72 in g]
        assert q
        count+=len(q)
        for role,v in banks.items():
            s=v[i].astype(float)
            pred=np.array(g)[(s[q]@s[g].T).argmax(1)]
            err=abs(pred-q)
            errors[role].append(5*np.minimum(err,72-err).mean())
    assert count==1145 and len(rows)==64
    return dict(metrics=functional({k:np.array(a) for k,a in errors.items()},[np.arange(64)],2.5,False),
                errors_deg=errors,families=[r['family'] for r in rows])

def core_inputs():
    assert_development(development_protocol())
    seq=list_sequences()
    with np.load(AN/'core50_consecutive_cls.npz',allow_pickle=True) as f:
        assert [str(k) for k in f['sequence_id']]==[f"s{s['session']}/{s['object_id']}" for s in seq]
        vec=f['features']
    rows=[];chunks=[]
    for s,v in zip(seq,vec):
        assert len(s['paths'])==len(v)
        rows.extend(dict(frame=f"s{s['session']}/{s['object_id']}/{p.stem}",object_id=s['object_id'],category=s['category'],session=s['session']) for p in s['paths'])
        chunks.append(normalized(np.asarray(v,dtype=np.float32)))
    assert len(rows)==13491
    return rows,np.concatenate(chunks)

def identity(banks,rows):
    keys=[r['frame'] for r in rows]
    scores={k:retrieval_by_object(dict(zip(keys,v)),rows) for k,v in banks.items()}
    scores['proposed']=read(AN/'abo2000_constrained_linear/retrieval.json')['per_object']['proposed']
    ids=sorted(scores['frozen'])
    assert all(sorted(s)==ids for s in scores.values()) and len(ids)==15
    metrics={m:functional({k:np.array([s[i][m] for i in ids]) for k,s in scores.items()},[np.arange(15)],tol)
             for m,tol in [('mAP',.002),('recall_at_1',.005)]}
    return dict(metrics=metrics,per_object=scores)

def main():
    torch.backends.cuda.matmul.allow_tf32=False
    rows=family_rows(choose_families()['internal_dev'])
    frozen,prop,_=stack_cache(rows)
    core_rows,core=core_inputs()
    with np.load(OUT/'fit_features.npz') as f:
        fit=f['frozen']
        ends=f['ends']
    data={'fit':{'frozen':fit},'dev':{'frozen':frozen.astype(np.float32)},'core':{'frozen':core}}
    numeric={}
    for k in ['control','candidate']:
        model=Rotations().to('cuda').eval().requires_grad_(False)
        model.load_state_dict(torch.load(OUT/f'{k}.pt',weights_only=True))
        numeric[k]={}
        for name,bank in data.items():
            bank[k],numeric[k][name]=measure(model,bank['frozen'])
    save('numerics.json',numeric)
    geo=geometry(rows,data['dev'],prop)
    save('geometry.json',geo)
    cat=categories(data['dev'],data['fit'],rows,ends)
    save('category.json',cat)
    angle=viewpoint(data['dev'],rows)
    save('viewpoint.json',angle)
    ident=identity(data['core'],core_rows)
    save('identity.json',ident)
    checks={'numerics':all(x['passed'] for r in numeric.values() for x in r.values()),
            'geometry':geo['gate']['passed']}
    for k,v in cat['metrics'].items():checks[k]=v['versus']['frozen']['status']
    for k,v in ident['metrics'].items():
        for ref in ['frozen','proposed']:checks[f'{k}_vs_{ref}']=v['versus'][ref]['status']
    checks['viewpoint']=angle['metrics']['versus']['frozen']['status']
    save('decision.json',dict(checks=checks,joint_success=all(v is True or v=='retained' for v in checks.values())))
if __name__=='__main__':main()
