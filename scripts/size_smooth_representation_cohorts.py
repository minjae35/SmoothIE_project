"""Historical paired-unit planning, with no new-arm development scores."""
from math import ceil
import numpy as np
from scipy.stats import nct, t, norm, beta, chi2
from audit_smooth_representation_exclusions import DEST,write
from smooth_representation_data import OUT,read

def main():
    old=read(OUT/'power.json')['estimates']
    out={}
    for name in ('retrieval_map_NI','retrieval_r1_NI','retrieval_map_superiority','viewpoint_NI','D_F_map'):
        v=old[name];sd=v['paired_sd'];gap=v['boundary_to_design_alternative'];alpha=v['alpha']
        def minimum(sd):
            for n in range(3,5000):
                if nct.sf(t.isf(alpha,n-1),n-1,gap*np.sqrt(n)/sd)>=.8:return n
        out[name]=dict(unit='independent query object',n=minimum(sd),n_using_95pct_upper_sd=minimum(sd*np.sqrt((v['n']-1)/chi2.ppf(.05,v['n']-1))))
    q=old['prototype_NI']['pooled_discordance']
    upper=beta.ppf(.95,6.5,56.5)
    for name,alpha,null,alt in [('category_NI',.05,-.01,0),('category_superiority',.025,.01,.02),('D_F_category',.05/3,.01,.02)]:
        def trial(discord):
            # Equal objects per category. Calibrate integer paired-difference test at the NI/superiority boundary.
            per=ceil(discord*((norm.isf(alpha)+norm.ppf(.8))/.01)**2/17)
            for k in range(max(1,per-6),per+100):
                n=17*k
                def simulate(delta,seed):
                    rng=np.random.default_rng(seed)
                    diff=rng.binomial(n,discord,60000)
                    return 2*rng.binomial(diff,(discord+delta)/(2*discord))-diff
                cutoff=np.quantile(simulate(null,12),1-alpha,method='higher')
                power=float((simulate(alt,13)>cutoff).mean())
                if power-1.96*np.sqrt(power*(1-power)/60000)>=.8:
                    return dict(query_objects=n,each_of_17_categories=k,power=power)
        out[name]=dict(central=trial(q),upper_discordance_scenario=trial(upper))
    video=old['D_F_action']
    out['D_F_video']=dict(groups=ceil(478*((norm.isf(.05/3)+norm.ppf(.8))*video['historical_bootstrap_se_proxy']/.01)**2))
    write('sample_size.json',dict(target=.8,paired_discordance=q,upper_discordance=upper,targets=out,
        scope='per endpoint, fixed balanced categories, per cohort, query objects only; extra reference objects, lost QC and clustering must be added. Joint power requires an independent technical sample.'))
    print(out,flush=True)
if __name__=='__main__':main()
