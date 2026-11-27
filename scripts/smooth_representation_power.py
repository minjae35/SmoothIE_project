"""Prospective sensitivity using historical paired development units only."""
import csv
from collections import Counter
import numpy as np
from scipy.stats import norm, t, nct
from scipy.optimize import brentq
from smooth_representation_data import OUT, AN, read, save


def paired(values, gap, alpha):
    n=len(values); sd=float(np.std(values,ddof=1)); se=sd/np.sqrt(n)
    crit=t.ppf(1-alpha,n-1)
    def power(g):return float(nct.sf(crit,n-1,g/se))
    return dict(n=n,paired_sd=sd,alpha=alpha,boundary_to_design_alternative=gap,
                power=power(gap),gap_at_80pct=brentq(lambda g:power(g)-.8,0,10*sd))


def binary(rows, column, alpha, null, alt):
    counts=Counter(r['category'] for r in rows)
    flips=sum(float(r['candidate_'+column])!=float(r['control_'+column]) for r in rows)
    q=(flips+.5)/(len(rows)+1)
    weights=np.array([1/(len(counts)*counts[r['category']]) for r in rows])
    rng=np.random.default_rng(0)
    def simulate(delta):
        # Same discordance probability across the fixed categories. Retains macro weights.
        disagree=max(q,abs(delta))
        u=rng.random((40000,len(rows)))
        return ((u<(disagree+delta)/2).astype(float)-(u>1-(disagree-delta)/2))@weights
    boundary=simulate(null)
    cut=np.quantile(boundary,1-alpha,method='higher')
    return dict(n=len(rows),categories=len(counts),singletons=sum(n==1 for n in counts.values()),
                historical_disagreements=flips,pooled_discordance=q,null=null,alternative=alt,alpha=alpha,
                power=float(np.mean(simulate(alt)>cut+1e-12)),critical=float(cut))


def main():
    ident=read(AN/'frozen_invertible_pilot/identity.json')['per_object']
    rows=list(csv.DictReader((AN/'abo2000_multiview_diagnosis/families.csv').open()))
    out={}
    for name,key,gap,alpha in [('retrieval_map_NI','mAP',.002,.05),('retrieval_r1_NI','recall_at_1',.005,.05),
                                ('retrieval_map_superiority','mAP',.005,.025),('D_F_map','mAP',.005,.05/3)]:
        out[name]=paired([v[key]-ident['frozen'][k][key] for k,v in ident['proposed'].items()],gap,alpha)
    for col in ['prototype','nearest']:
        out[col+'_NI']=binary(rows,col,.05,-.01,0)
    out['category_superiority']=binary(rows,'prototype',.025,.01,.02)
    out['D_F_category']=binary(rows,'prototype',.05/3,.01,.02)
    pose=read(AN/'abo_information_audit/viewpoint.json')['errors_by_family']
    out['viewpoint_NI']=paired([v-pose['frozen'][k] for k,v in pose['proposed'].items()],2.5,.05)
    video=read(AN/'instance_aware/hmdb51_exploratory.json')
    lo,hi=video['contrasts']['candidate_minus_control']['category_balanced_top1']['ci95']
    se=(hi-lo)/(2*norm.ppf(.975))
    out['D_F_action']=dict(groups=video['eval_groups'],alpha=.05/3,null=.01,alternative=.02,
        historical_bootstrap_se_proxy=se,power=float(norm.sf(norm.isf(.05/3)-.01/se)))
    save('power.json',dict(estimates=out,target=.80,scope='planning conditional on historical variability; not observations of the new arms',
        joint_NI_upper_bound_proxy=min(v['power'] for k,v in out.items() if k.endswith('_NI')),
        methods=['paired noncentral t for continuous object differences using historical Proposed minus Frozen',
                 'paired ternary Monte Carlo 40000 draws under each boundary/alternative using historical Candidate/Control discordance; fixed category counts',
                 'action uses historical group-bootstrap interval width; D-F superiority family uses conservative first Holm alpha',
                 'uncertain historical effect variability, singleton strata and baseline dependence preclude exact joint power; underpowered claims remain unconfirmed']))
    print({k:round(v['power'],3) for k,v in out.items()})
if __name__=='__main__':main()
