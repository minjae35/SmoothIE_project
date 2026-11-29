"""Paired error onsets on complete development edges against fixed identity galleries."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from viewpoint_identity_inputs import OUT,OLD,AN,EV,save,read,sha
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_direction"))
from common_direction_eval import transform
from common_direction_robustness import arm_head
from readout_data import list_sequences

MODELS=('C','Control','Proposed')


def intervals(point,bs):
    q=np.quantile(bs,[.025,.975])
    return dict(point=float(point),ci95=q.tolist())


def acceleration(x,y,z):
    a=y-x;b=z-y
    return np.linalg.norm(b-a,axis=1)/np.maximum(np.linalg.norm(a,axis=1)+np.linalg.norm(b,axis=1),1e-8)


def directed(unit,session,z,keys,edges,refs):
    """edges in acquisition order, with no bridging of filtered slots."""
    ids=sorted(refs)
    own=ids.index(unit)
    scores=np.stack([(z@refs[k].T).max(1) for k in ids],axis=1)
    tie=scores>=scores.max(1,keepdims=True)-1e-8
    hit=tie.argmax(1)==own
    margin=scores[:,own]-np.max(np.delete(scores,own,axis=1),axis=1)
    ix={k:i for i,k in enumerate(keys)}
    rows=[]
    for sign in (1,-1):
        pairs=[(ix[a],ix[b]) if sign==1 else (ix[b],ix[a]) for a,b in edges]
        prev={b:a for a,b in pairs}
        assert len(prev)==len(pairs)
        a,b=np.asarray(pairs).T
        h0,h1=hit[a],hit[b]
        before=np.array([prev.get(x,-1) for x in a])
        early=np.array([prev.get(x,-1) for x in before])
        lag=np.full(len(a),np.nan);cur=lag.copy()
        valid=before>=0
        cur[valid]=acceleration(z[before[valid]],z[a[valid]],z[b[valid]])
        valid=early>=0
        lag[valid]=acceleration(z[early[valid]],z[before[valid]],z[a[valid]])
        rows.append(np.column_stack([h0,h1,margin[a],lag,cur,tie[a].sum(1)>1]))
    return (unit,session,np.concatenate(rows))


def panel(name,meta,aux,head):
    if name=='ABO':
        rows=meta['abo']
        with np.load(EV/'C_abo.npz') as f:z=transform(head,f['dev'])
        ref=transform(head,aux['catalog']); gallery=defaultdict(dict)
        for i,r in enumerate(rows):
            gallery[r['category']][r['item']]=ref[[g['item_id']==r['item'] for g in meta['catalog']]]
        for i,r in enumerate(rows):
            sel=set(r['slots']); edges=[(v,(v+1)%72) for v in sorted(sel) if (v+1)%72 in sel]
            refs=gallery[r['category']]
            if edges and len(refs)>1:yield directed(r['item'],'spin',z[i],range(72),edges,refs)
    elif name=='CO3D':
        z=transform(head,aux['co']); ix={k:i for i,k in enumerate(meta['co_keys'])}
        gal=defaultdict(dict)
        for obj,rows in meta['co_ref'].items():
            gal[meta['co_categories'][obj]][obj]=z[[ix[k] for k in rows]]
        for obj,rows in meta['co_edges'].items():
            if not rows:continue
            keys=sorted({k for a,b,_ in rows for k in (a,b)})
            yield directed(obj,'sequence',z[[ix[k] for k in keys]],keys,[(a,b) for a,b,_ in rows],
                           gal[meta['co_categories'][obj]])
    else:
        with np.load(EV/'C_retrieval.npz') as f:z=transform(head,f['clean'])
        seq=list_sequences();offset=0;gal=defaultdict(dict);queries=[]
        for s in seq:
            n=len(s['paths']);bank=z[offset:offset+n];offset+=n
            if s['session']==2:gal[s['category']][s['object_id']]=bank
            else:queries.append((s,bank))
        assert offset==len(z)
        for s,bank in queries:
            keys=s['frame_index'];yield directed(s['object_id'],s['session'],bank,keys,
                list(zip(keys[:-1],keys[1:])),gal[s['category']])


def association(groups,which,boot):
    # Conditional on correct starts. The preceding-only statistic is the primary association.
    pieces=defaultdict(list)
    for obj,blocks in groups.items():
        for arr in blocks:
            eligible=(arr[:,0]>0)&np.isfinite(arr[:,which])
            if eligible.any():pieces[obj].append(arr[eligible])
    if not pieces:return dict(n=0,status='no supported paths')
    stack=np.concatenate([x for block in pieces.values() for x in block])
    event_count=int(np.sum(1-stack[:,1]))
    if event_count in (0,len(stack)):
        return dict(n=len(stack),clusters=len(pieces),events=event_count,status="no within-sample outcome variation")
    knots=np.quantile(stack[:,2],[.25,.5,.75])
    sd=stack[:,which].std()
    if sd<=1e-12:return dict(n=len(stack),status='no variation')
    stats=[]; objects=sorted(groups)
    for obj in objects:
        g=np.zeros((7,7))
        for v in pieces.get(obj,[]):
            m=v[:,2]
            x=np.column_stack((v[:,which]/sd,m,*[np.maximum(m-k,0) for k in knots],1-v[:,1]))
            x-=x.mean(0)
            g[:6,:6]+=x.T@x
        count=sum(map(len,pieces.get(obj,[])))
        stats.append(g[:6,:6]/max(count,1))
    data=np.stack(stats)
    def estimate(grams):
        left=grams[:,:5,:5]
        valid=np.linalg.matrix_rank(left)==5
        val=np.full(len(left),np.nan)
        val[valid]=(np.linalg.pinv(left[valid])@grams[valid,:5,5:6])[:,0,0]
        return val
    point=estimate(data.mean(0)[None])[0]
    draws=estimate((boot@data.reshape(len(objects),-1)).reshape(-1,6,6))
    good=np.isfinite(draws)
    ans=dict(n=len(stack),clusters=len(pieces),sd=float(sd),events=int(np.sum(1-stack[:,1])),valid_draws=int(good.sum()))
    if np.isfinite(point) and good.mean()>.95:ans.update(intervals(point,draws[good]))
    return ans


def run():
    meta=read(OUT/'inputs.json')
    assert sha(OUT/'protocol.json')==meta['hashes']['outputs/smoothie_analysis/viewpoint_identity_transitions/protocol.json']
    assert sha(OUT/'extra_C.npz')==meta['extra_cache_sha']
    report={};unitout={}
    for name in ('ABO','CO3D','CORe50'):
        groups={};units={};metrics={};events={}
        for arm in MODELS:
            by=defaultdict(list)
            with np.load(OUT/'extra_C.npz') as aux:
                for obj,session,v in panel(name,meta,aux,arm_head(arm)):
                    by[obj].append(v)
            groups[arm]=by;units[arm]=sorted(by)
            assert units[arm]==units['C']
        n=len(units['C'])
        boot=np.random.default_rng(0).multinomial(n,np.full(n,1/n),size=10000)/n
        for arm in MODELS:
            by=groups[arm];events[arm]=np.zeros(6,int);data=[];unitout[name+'_'+arm]={}
            for obj in units[arm]:
                v=np.concatenate(by[obj]);x,y=v[:,:2].astype(bool).T
                common=x.copy()
                others=[np.concatenate(groups[k][obj]) for k in ('Control','Proposed')]
                common=(others[0][:,0]>0)&(others[1][:,0]>0)
                counts=[len(x),sum(x&~y),sum(~x&y),sum(x&y),sum(~x&~y),int(sum(v[:,5]))]
                events[arm]+=counts
                u=dict(accuracy=x.mean(),onset=(x&~y).mean(),recovery=(~x&y).mean(),
                       both_wrong=(~x&~y).mean(),both_correct=(x&y).mean(),
                       conditional=(~y[x]).mean() if x.any() else np.nan,
                       common_onset=(~y[common]).mean() if common.any() else np.nan)
                for pos,k in [(3,'lag_irreg'),(4,'current_irreg')]:
                    finite=np.isfinite(v[:,pos])
                    u[k]=v[finite,pos].mean() if finite.any() else np.nan
                data.append(list(u.values()))
                unitout[name+'_'+arm][obj]=dict(counts=list(map(int,counts)),**{k:float(t) if np.isfinite(t) else None for k,t in u.items()})
            metrics[arm]=dict(zip(u,np.array(data).T))
        def summary(v):
            mask=np.isfinite(v)
            if not mask.any():return None
            w=boot[:,mask];den=w.sum(1);ok=den>0
            return dict(**intervals(v[mask].mean(),(w[ok]@v[mask])/den[ok]),n_units=int(mask.sum()))
        contrasts={}
        for ref in ('C','Control'):
            contrasts[ref]={k:summary(v-metrics[ref][k]) for k,v in metrics['Proposed'].items()}
        delta=metrics['Proposed']['onset']-metrics['Control']['onset']
        affected={a:sum(unitout[name+'_'+a][i]['counts'][1]>0 for i in units[a]) for a in MODELS}
        report[name]=dict(n=n,directed_edges=int(events['C'][0]),events={a:v.tolist() for a,v in events.items()},
            objects_with_onsets=affected,point_by_model={a:{k:summary(v) for k,v in data.items()} for a,data in metrics.items()},
            proposed_minus=contrasts,association={k:association(groups['Control'],col,boot) for k,col in [('preceding',3),('same_event',4)]},
            sensitivity_mde=float(2.802*delta.std(ddof=1)/np.sqrt(n)) if delta.std(ddof=1)>0 else None,sd_paired_onset=float(delta.std(ddof=1)))
    save('per_object.json',unitout);save('results.json',report)


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()
