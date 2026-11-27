"""Family-block geometry inference with fixed-C angles and fit-only risk normalizers."""
import numpy as np
import torch
from formation_ssl import angle_of, METRICS

NAMES = (*METRICS, "speed_log_ratio", "risk")


def blocks(labels):
    names, group = np.unique(labels,return_inverse=True)
    n = len(names)
    picks = np.random.default_rng(0).integers(n,size=(10000,n))
    counts = np.zeros((len(picks)+1,n),np.int16)
    counts[0] = 1
    np.add.at(counts,(np.arange(1,len(counts))[:,None],picks),1)
    return group,counts


def ci(sample):
    sample=np.asarray(sample)
    if not np.isfinite(sample[0]):
        return dict(point=None,ci95=None,lower95=None,upper95=None,undefined_draws=int((~np.isfinite(sample[1:])).sum()))
    if not np.isfinite(sample[1:]).all():
        return dict(point=float(sample[0]),ci95=None,lower95=None,upper95=None,undefined_draws=int((~np.isfinite(sample[1:])).sum()))
    lo,low1,up1,hi=np.quantile(sample[1:],[.025,.05,.95,.975])
    return dict(point=float(sample[0]),ci95=[float(lo),float(hi)],lower95=float(low1),upper95=float(up1))


def angles(points):
    z=torch.from_numpy(np.asarray(points)).double()
    fine,fok=angle_of(z[:,2]-z[:,1],z[:,3]-z[:,2])
    wide,wok=angle_of(z[:,2]-z[:,0],z[:,4]-z[:,2])
    return tuple(v.numpy() for v in (fine,fok,wide,wok))


def terms(points,ref,ref_ok):
    fine,good,wide,wide_ok=angles(points)
    chord=np.linalg.norm(np.diff(points.astype(np.float64),axis=1),axis=2)
    log=np.log(np.maximum(chord,1e-12))
    edges=1-np.einsum("wtd,wtd->wt",points[:,:-1].astype(float),points[:,1:].astype(float))
    return dict(d5=edges,d5_p95=edges,excess=np.where(good&wide_ok,np.maximum(0,fine-.5*wide),np.nan),
                paired=np.where(good&ref_ok,np.maximum(0,fine-.5*ref),np.nan),
                jerk=np.where((chord>=1e-6).all(1),abs(np.diff(log,n=2,axis=1)).mean(1),np.nan),
                coarse=np.where(wide_ok,wide,np.nan),coarse_p90=np.where(wide_ok,wide,np.nan),
                speed_log_ratio=np.where(good,abs(log[:,1]-log[:,2]),np.nan))


def aggregate(values,groups,multiplicity,mask,quantile=None):
    n=multiplicity.shape[1]
    family_sizes=np.bincount(groups,minlength=n)
    groups=np.broadcast_to(groups[:,None],(len(groups),values.shape[1] if values.ndim==2 else 1)).ravel()
    values=values.ravel()
    groups,values=groups[mask.ravel()],values[mask.ravel()]
    if not len(values):
        return np.full(len(multiplicity),np.nan)
    wt=1/family_sizes[groups]
    if quantile is None:
        num=np.bincount(groups,weights=values*wt,minlength=n)
        den=np.bincount(groups,weights=wt,minlength=n)
        top,bottom=multiplicity@num,multiplicity@den
        return np.divide(top,bottom,out=np.full(len(top),np.nan),where=bottom>0)
    order=np.argsort(values,kind="stable")
    groups,values,wt=groups[order],values[order],wt[order]
    out=[]
    for c in np.array_split(multiplicity,max(1,(len(multiplicity)+127)//128)):
        cum=np.cumsum(c[:,groups]*wt,axis=1)
        thresholds=quantile*cum[:,-1,None]
        out.extend(np.where(cum[:,-1]>0,values[(cum>=thresholds).argmax(1)],np.nan))
    return np.asarray(out)


def score_banks(banks,ref_key,labels,fit):
    group,counts=blocks(labels)
    _,_,ref,ref_ok=angles(banks[ref_key])
    tt={k:terms(z,ref,ref_ok) for k,z in banks.items()}
    validity={}
    results={}
    native={}
    # Each observation retains its own masks and is additionally scored on shared
    # model support. Clean C defines every Fixed E reference, including lighting.
    for key,t in tt.items():
        condition=key.split('/')[1]
        peers=[other for name,other in tt.items() if name.split('/')[1]==condition]
        validity[key]={}
        metrics={}
        native[key]={}
        for name,v in t.items():
            valid=np.isfinite(v)
            common=np.logical_and.reduce([np.isfinite(p[name]) for p in peers])
            if len(banks)==2: # monitor: keep matching windows in the clean/light contrast
                common=np.logical_and.reduce([np.isfinite(p[name]) for p in tt.values()])
            validity[key][name]=dict(all=int(valid.size),own=int(valid.sum()),common=int(common.sum()))
            q={"d5_p95":.95,"coarse_p90":.90}.get(name)
            metrics[name]=aggregate(v,group,counts,common,q)
            pt=aggregate(v,group,counts[:1],valid,q)[0]
            native[key][name]=float(pt) if np.isfinite(pt) else None
        metrics["risk"]=np.maximum(0,(np.stack([metrics[k] for k in METRICS],axis=-1)-fit["cap"])/fit["scale"]).mean(axis=-1)
        results[key]=metrics
    return results,validity,native


def summary(results):
    return {k:{m:ci(v) for m,v in d.items()} for k,d in results.items()}


def difference(a,b):
    return {k:ci(a[k]-b[k]) for k in a}
