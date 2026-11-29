"""V3 primary and secondary-lighting retrieval on the existing 15-object development cohort."""
from collections import defaultdict
import numpy as np

from smoothie.data.core50 import DEV_GALLERY_SESSION,DEV_QUERY_SESSIONS
from smoothie.metrics.retrieval import retrieval_scores_tie_aware


def object_results(rows,clean,query_bank):
    if clean.shape!=query_bank.shape or len(clean)!=len(rows):
        raise ValueError("Different retrieval features or sample order")
    partitions=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):
        if r['session']==DEV_GALLERY_SESSION:
            partitions[r['category']]['gallery'].append(i)
        elif r['session'] in DEV_QUERY_SESSIONS:
            partitions[r['category']][r['object_id']].append(i)
        else:
            raise ValueError("Unregistered CORe50 session")
    scores={}
    for category,p in partitions.items():
        gallery=p['gallery']
        gid=[rows[i]['object_id'] for i in gallery]
        for obj,ix in p.items():
            if obj=='gallery':continue
            if obj not in gid or len(set(gid))<2:raise ValueError("Invalid same-category gallery")
            value=retrieval_scores_tie_aware(query_bank[ix],[obj]*len(ix),clean[gallery],gid)
            scores[obj]=dict(category=category,**value)
    if len(scores)!=15 or len(partitions)!=3:raise ValueError("CORe50 cohort changed")
    return scores


def compare(scores, focal="S", controls=("C","M")):
    keys=sorted(scores['C'])
    rng=np.random.default_rng(0)
    draws=rng.integers(len(keys),size=(10000,len(keys)))
    cats=np.array([scores['C'][k]['category'] for k in keys])
    by_cat=np.unique(cats)
    cat_draws=rng.integers(len(by_cat),size=(10000,len(by_cat)))
    out={}
    for metric in ('mAP','recall_at_1'):
        vals={a:np.array([ss[k][metric] for k in keys]) for a,ss in scores.items()}
        contrasts={}
        for arm in controls:
            delta=vals[focal]-vals[arm]
            category_effect=np.array([delta[cats==c].mean() for c in by_cat])
            contrasts[focal+'_minus_'+arm]=dict(point=float(delta.mean()),paired_ci95=np.quantile(
                delta[draws].mean(1),[.025,.975]).tolist(),category_block_ci95=np.quantile(
                category_effect[cat_draws].mean(1),[.025,.975]).tolist())
        out[metric]=dict(mean={k:float(v.mean()) for k,v in vals.items()},contrasts=contrasts)
    return out
