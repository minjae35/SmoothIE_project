"""Locked effect sizes, clustered uncertainty and separate decision axes."""
from collections import defaultdict
import numpy as np
from cache_smooth_representation_dev import AN,DEST,read
from eval_instance_aware_retrieval import geometry_gate
from eval_fourier_proposed import contrast
from eval_smooth_representation_main import dump

N=10000
D='patch_order';E='patch_copy';F='patch_order_no_ab'
ARMS=['cls_base','patch_base','cls_order',D,E,F]

def holm(p):
    ordered=sorted(p,key=p.get);adjusted={};last=0.
    for i,k in enumerate(ordered):
        last=max(last,min(1.,(len(p)-i)*p[k]));adjusted[k]=last
    return adjusted

def spread(point,draw,margin=0):
    return dict(point=float(point),ci95=np.quantile(draw,[.025,.975]).tolist(),
                lower=float(np.quantile(draw,.05)),upper=float(np.quantile(draw,.95)),
                p=(1+int(np.sum(draw-point>=point-margin)))/(N+1),margin=margin)

def macro(x,groups):
    rng=np.random.default_rng(0);vals=[];point=[]
    for g in groups:
        draws=rng.choice(g,size=(N,len(g)))
        point.append(x[g].mean());vals.append(x[draws].mean(axis=1))
    return np.mean(point),np.mean(vals,axis=0)

def video(x,rows):
    groups=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):groups[r['class']][r['source']].append(i)
    rng=np.random.default_rng(0);stats=[];point=[]
    for cat in sorted(groups):
        gs=[groups[cat][k] for k in sorted(groups[cat])]
        sums=np.array([x[g].sum() for g in gs]);counts=np.array([len(g) for g in gs])
        ix=rng.integers(len(gs),size=(N,len(gs)))
        stats.append(sums[ix].sum(1)/counts[ix].sum(1));point.append(sums.sum()/counts.sum())
    return np.mean(point),np.mean(stats,axis=0)

def ref_sensitivity(folder,names,labels,ref_labels):
    # Bootstrap fixed categories' reference families. The same weights are used for every model.
    cats=np.unique(ref_labels);truth=np.array([list(cats).index(y) for y in labels])
    rows=[np.flatnonzero(labels==c) for c in np.unique(labels)]
    results={}
    for name in names:
        rng=np.random.default_rng(0)
        with np.load(folder/(name+'_reference.npz')) as a:
            ref=a['means'].astype(np.float64);q=a['q'].mean(1)
        best=np.full((N,len(labels)),-np.inf);pred=np.zeros(best.shape,np.int16)
        for ci,c in enumerate(cats):
            group=ref[ref_labels==c];count=len(group)
            weights=rng.multinomial(count,np.full(count,1/count),size=N).astype(np.float64)
            gram=group@group.T
            den=np.sqrt(np.maximum(((weights@gram)*weights).sum(1),1e-16))[:,None]
            logits=(weights@(group@q.T))/den
            higher=logits>best;pred[higher]=ci;np.maximum(best,logits,out=best)
        results[name]=np.mean([(pred[:,g]==truth[g]).mean(1) for g in rows],axis=0)
    return {base:np.quantile(results[D]-results[base],[.025,.975]).tolist() for base in results if base!=D}

def summarize():
    folder=DEST/'evaluation'
    raw={p.stem:read(p) for p in folder.glob('*.json') if p.stem in {'frozen','proposed','control2000','candidate2000',*ARMS,*[a+'_own' for a in ARMS]}}
    required={'frozen','proposed','control2000','candidate2000',*ARMS}
    assert required.issubset(raw)
    old=np.load(AN/'abo2000_multiview_diagnosis/features.npz')
    classes=old['dev_labels']; ref_labels=old['fit_labels']
    catgroups=[np.flatnonzero(classes==c) for c in np.unique(classes)]
    fam=read(DEST/'dev_readout_lock.json')['families'];ids=sorted(raw[D]['identity'])
    clips=read(AN/'instance_aware/hmdb51_lock.json')['eval']
    stat={}
    for name,r in raw.items():
        p=r['prediction']
        arrays=dict(d5=[r['geometry']['distances'][f]['d5'] for f in fam],
            category=r['category']['category'],nearest=r['category']['nearest'],viewpoint=r['viewpoint'],
            map=[r['identity'][i]['mAP'] for i in ids],r1=[r['identity'][i]['recall_at_1'] for i in ids],
            action=r['action'],gain=p['ordered']['gain'],ordered=p['ordered']['q_top1'],
            copy=p['ordered']['copy_top1'],shuf=p['shuffled_past']['q_top1'],sequence_shuffle=p['shuffled_sequence']['q_top1'])
        stat[name]={}
        for k,a in arrays.items():
            v=np.array(a,float)
            stat[name][k]=video(v,clips) if k=='action' else macro(v,catgroups if k in ('category','nearest') else [np.arange(len(a))])
    def linear(k,weights,margin=0):
        point=sum(w*stat[a][k][0] for a,w in weights.items())
        draws=sum(w*stat[a][k][1] for a,w in weights.items())
        return spread(point,draws,margin)
    def diff(k,a,b,m=0):return linear(k,{a:1,b:-1},m)
    effects={}
    for name in ARMS:
        effects[name]={b:{k:diff(k,name,b) for k in stat[name]} for b in ['frozen','proposed',*([] if name==F else [F])]}
    primary_baselines=['frozen','proposed']
    ni={}
    for k,refs,bound,sign in [('category',['frozen'],-.01,1),('nearest',['frozen'],-.01,1),('viewpoint',['frozen'],-2.5,-1),
                              ('map',primary_baselines,-.002,1),('r1',primary_baselines,-.005,1)]:
        for b in refs:
            interval=linear(k,{D:sign,b:-sign},bound)
            interval['status']='pass' if interval['lower']>bound else 'loss' if interval['upper']<bound else 'unconfirmed'
            ni[k+'_'+b]=interval
    u={};pvals={}
    for k,margin in [('map',.005),('category',.01)]:
        u[k]={b:diff(k,D,b,margin) for b in primary_baselines}
        pvals[k]=max(v['p'] for v in u[k].values())
    ua=holm(pvals)
    df={k:diff(k,D,F,m) for k,m in [('map',.005),('category',.01),('action',.01)]}
    df_adj=holm({k:v['p'] for k,v in df.items()})
    mech={}
    for k in ['d5','map','category','gain']:
        for tag,w in [('B-A',{'patch_base':1,'cls_base':-1}),('D-C',{D:1,'cls_order':-1}),
                      ('C-A',{'cls_order':1,'cls_base':-1}),('D-B',{D:1,'patch_base':-1}),
                      ('interaction',{D:1,'patch_base':-1,'cls_order':-1,'cls_base':1})]:
            if k=='d5':w={a:-v for a,v in w.items()}
            mech[k+'_'+tag]=linear(k,w)
    factor_adj=holm({k:v['p'] for k,v in mech.items()})
    p=diff('gain',D,E,.02)
    v1,t1=stat[D]['ordered'];v2,t2=stat[D]['shuf']
    v3,t3=stat[E]['ordered'];v4,t4=stat[E]['shuf']
    interaction=spread(v1-v2-v3+v4,t1-t2-t3+t4)
    pred=dict(gain=p,ordered_vs_E=diff('ordered',D,E),ordered_vs_Frozen=diff('ordered',D,'frozen'),history_interaction=interaction)
    ppass=p['ci95'][0]>.02 and all(pred[k]['lower']>0 for k in ('ordered_vs_E','ordered_vs_Frozen','history_interaction'))
    g=raw[D]['geometry'];gate=geometry_gate(g,raw[E]['geometry']);checks=gate['checks']
    net={}
    for k in ('paired','jerk'):
        net[k]=contrast({f:v[k] for f,v in raw['frozen']['geometry']['families'].items()},{f:v[k] for f,v in g['families'].items()})
    s_ok=all(checks[k] for k in ('windows_complete','d5_upper','p95_upper','d5_versus_frozen','excess','fixed_e','jerk','turning','candidate_preservation')) and all(v['passes_10'] for v in net.values())
    i_ok=g['preservation']['passed'] and all(v['status']=='pass' for v in ni.values())
    utility_ok=all(ni[k]['status']=='pass' for k in ('category_frozen','nearest_frozen','map_frozen','map_proposed','r1_frozen','r1_proposed')) and min(ua.values())<.05
    replicate=s_ok and i_ok and any(all(v['point']>=v['margin'] for v in u[k].values()) for k in u)
    endpoint=read(DEST/'endpoint.json')
    own={}
    for a in ARMS:
        n=a+'_own' if a+'_own' in raw else a
        own[a]={k:stat[n][k][0]-stat[a][k][0] for k in stat[a]}
    chosen={a:a+'_own' if a+'_own' in raw else a for a in ARMS}
    alt_df={k:diff(k,chosen[D],chosen[F],m) for k,m in [('map',.005),('category',.01),('action',.01)]}
    cat_scores=np.array(raw[D]['category']['category'])-np.array(raw['frozen']['category']['category'])
    rng=np.random.default_rng(0); bycat=np.stack([cat_scores[rng.choice(g,size=(N,len(g)))].mean(1) for g in catgroups],1)
    sampled=rng.integers(len(catgroups),size=bycat.shape)
    catpop=np.quantile(np.take_along_axis(bycat,sampled,axis=1).mean(1),[.025,.975])
    summary=dict(common_epoch=endpoint['common'],means={a:{k:v[0] for k,v in d.items()} for a,d in stat.items()},
        S=dict(pass_all=s_ok,checks=checks,net_vs_frozen=net,matched_legacy=gate),I=dict(pass_all=i_ok,structural=g['preservation'],functional=ni),
        U=dict(pass_all=utility_ok,superiority=u,holm=ua),P=dict(pass_all=ppass,effects=pred),G='unconfirmed',
        D_minus_F=dict(effects=df,holm=df_adj,own_endpoints=alt_df),factors=mech,factor_holm=factor_adj,comparisons=effects,
        own_minus_common=own,category_population_sensitivity_D_Frozen_ci=catpop,
        reference_resample_category_ci=ref_sensitivity(folder,[D,F,'frozen','proposed'],classes,ref_labels),
        joint_development=bool(s_ok and i_ok and utility_ok),replication_trigger=bool(replicate),official_test_used=False)
    dump(DEST/'development_decision.json',summary)
    print('development decision',s_ok,i_ok,utility_ok,ppass,'replicate',replicate)
