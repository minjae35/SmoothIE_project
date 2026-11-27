"""Registered development contrasts, including family-block recomputation of spectrum."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from formation_geometry import blocks, ci
from summarize_smooth_representation import macro, video


def paired_family(values):
    values=np.asarray(values,dtype=float)
    _,weights=blocks(np.arange(len(values)))
    return ci(weights@values/len(values))


def semantic_scores(raw, grouped, hmdb=False):
    def resample(val):
        pt,bs=video(val,grouped) if hmdb else macro(val,grouped)
        return np.r_[pt,bs]
    samples={k:resample(np.asarray(v)) for k,v in raw.items()}
    return dict(by_arm={a:ci(s) for a,s in samples.items()},
                contrasts={"S_minus_"+a:ci(samples["S"]-samples[a]) for a in ("C","M")})


def spectrum(z,counts):
    # All 72 registered views per family. Each replicate builds its own centered
    # covariance. Family-wise rank values cannot be averaged to estimate this rank.
    z=np.asarray(z,dtype=np.float64)
    z=z/np.linalg.norm(z,axis=2,keepdims=True)
    nf,nv,dim=z.shape
    products=np.einsum('fvi,fvj->fij',z,z,optimize=True).reshape(nf,-1)
    sums=z.sum(1)
    total=nf*nv
    def batch(w):
        cov=(w@products).reshape(-1,dim,dim)
        means=w@sums
        cov-=means[:,:,None]*means[:,None,:]/total
        cov/=total-1
        ev=np.maximum(np.linalg.eigvalsh(cov),0)
        ev[ev<1e-8*ev[:,-1,None]]=0
        mass=ev.sum(1)
        prob=ev/np.maximum(mass[:,None],1e-100)
        rank=np.exp(-(prob*np.log(np.maximum(prob,1e-100))).sum(1))/dim
        rank[mass/dim<=1e-8]=np.nan
        return np.column_stack([rank,mass/dim])
    batches=[counts[i:i+8].astype(float) for i in range(0,len(counts),8)]
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=min(12,len(os.sched_getaffinity(0)))) as pool:
        return np.concatenate(list(pool.map(batch,batches)))


def joint_development_power(objects, historical_sd, historical_upper):
    """Plug-in power on the exposed cohort only. Bootstrap both contrasts together."""
    from scipy.stats import chi2
    keys=sorted(objects["C"])
    delta=np.array([[objects["S"][k]["mAP"]-objects[a][k]["mAP"] for a in ("C","M")] for k in keys])
    cats=np.array([objects["C"][k]["category"] for k in keys])

    def simulate(samples, prior, upper):
        n=len(samples)
        centered=samples-samples.mean(0)
        empirical=centered.std(0,ddof=1)
        if np.any(empirical==0):
            return dict(n=n,estimate=None,reason="unidentified paired variation")
        limits=empirical*np.sqrt((n-1)/chi2.ppf(.05,n-1))
        if prior is not None:
            empirical[0]=max(empirical[0],prior)
            limits[0]=max(limits[0],upper)
        rng=np.random.default_rng(0)
        outer=rng.integers(n,size=(2000,n))
        inner=rng.multinomial(n,np.full(n,1/n),size=10000)/n
        rates={}
        for name,sd in [("estimated",empirical),("sd_upper95_sensitivity",limits)]:
            population=.010+centered/centered.std(0,ddof=1)*sd
            hits=0
            for batch in np.array_split(outer,40):
                xb=population[batch]
                means=(inner@xb.transpose(1,0,2).reshape(n,-1)).reshape(len(inner),len(batch),2)
                hits+=int((np.quantile(means,.025,axis=0)>.005).all(1).sum())
            rates[name]=hits/len(outer)
        return dict(n=n,observed_covariance=np.cov(samples.T).tolist(),model_sd=empirical.tolist(),
                    gaussian_sd_upper_assumption=limits.tolist(),estimated_power=rates,
                    simulated_joint_target=.010,threshold=.005,outer=2000,inner=10000)
    return dict(object_blocks=simulate(delta,historical_sd,historical_upper),
                category_block_sensitivity=simulate(np.stack([delta[cats==c].mean(0) for c in np.unique(cats)]),None,None),
                independent_joint_power=None,independent_status="DEVELOPMENT_ONLY")
