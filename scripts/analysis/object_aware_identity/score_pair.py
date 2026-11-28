"""Single frozen development readout for the matched A+B contrast."""
from collections import defaultdict
from pathlib import Path
import sys
_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_ROOT / 'src'), str(_ROOT / 'scripts'), str(_ROOT / 'scripts/analysis'), str(_ROOT / 'scripts/analysis/factorized_cross_reconstruction')]
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from fit import Factorized, AN, OUT as OLD, ROOT, read, write, digest
from inputs import DEST, META
from evaluate import apply, score_models, assess, catalogs, unit, bootstrap
from control_followup import archived_draws
from formation_geometry import ci


def backgrounds(models):
    data=read(DEST/'manifest.json')
    index=np.array(data['evalrows'])
    own,az=index.T
    meta=read(META)
    cohort=sorted(set(own))
    cache=np.load(DEST/'eval.npy',mmap_mode='r')
    photos=np.load(OLD/'catalog.npy')
    by_arm={}; per={}
    for name,model in models.items():
        # Same global normalization as the clean deployment readout.
        z=apply(model,cache)
        ref=apply(model,photos)
        observations=defaultdict(list)
        for bg in range(4):
            full=np.zeros((64,72,768),np.float32)
            full[own,az]=z[:,bg]
            for obj,out in catalogs(full,ref,meta).items():
                observations[obj].append(out['top1'])
        # Every reference centroid excludes all views of the queried product
        # and gives each of the other products the same weight.
        obj_means=np.stack([z[own==k,1:].mean(0) for k in cohort])
        all_means=obj_means.sum(0)
        records={}
        for j,i in enumerate(cohort):
            item=meta['abo'][i]['item']
            centroids=unit(all_means-obj_means[j])
            sims=z[own==i,1:]@centroids.T
            ties=sims>=sims.max(-1,keepdims=True)-1e-8
            scene_acc=np.diagonal(ties/ties.sum(-1,keepdims=True),axis1=1,axis2=2).mean()
            white,*changed=observations[item]
            records[item]=dict(white=white,changed=np.mean(changed),drop=white-np.mean(changed),
                               scene=scene_acc,by_plate=changed)
        per[name]=records
        by_arm[name]={k:bootstrap([records[obj][k] for obj in sorted(records)]) for k in ('white','changed','drop','scene')}
    return by_arm,per


@torch.inference_mode()
def score():
    lock=read(DEST/'protocol.json')
    assert all(digest(ROOT/n)==v for n,v in lock['inputs'].items())
    receipt=read(DEST/'fit_receipt.json')
    assert receipt['schedule']==digest(DEST/'training_schedule.json')
    models={}
    for a in lock['arms']:
        ck=torch.load(DEST/(a+'.pt'),weights_only=True,map_location='cpu')
        assert ck['arm']==a and ck['schedule']==receipt['schedule'] and ck['protocol']==digest(DEST/'protocol.json') and ck['step']==1000
        models[a]=Factorized().eval(); models[a].load_state_dict(ck['model'])
    history,scale,raw,context=score_models(models,inspect_blocks=False)
    prior=read(OLD/'results.json'); frozen='Frozen'
    history[frozen]=archived_draws(frozen,read(OLD/'per_unit.json'),prior,context)
    scale[frozen]=prior['scale'][frozen]
    comp=('Frozen','Control')
    decision=assess(history,scale,'Proposed',comp,context['exposure'],inspect_blocks=False)
    bg,records=backgrounds({frozen:None,**models})
    effects={a:{k:ci(bg['Proposed'][k]-bg[a][k]) for k in bg[a]} for a in comp}
    guard={k:effects['Frozen'][k]['lower95']>=-.01 for k in ('changed','scene')}
    decision['gates']['background_noninferiority']=guard
    if not all(guard.values()):
        decision['decision']='NO_EXPANSION'
    raw['background_by_product']=records
    write('per_unit.json',raw,DEST)
    elapsed=read(DEST/'cache_receipt.json')['seconds']+receipt['seconds']
    write('results.json',dict(**decision,means={a:{k:ci(v) for k,v in t.items()} for a,t in history.items()},
           scale=scale,background={a:{k:ci(v) for k,v in t.items()} for a,t in bg.items()},
           background_effects=effects,counts=context['counts'],core_objects=context['core_objects'],
           recognition_products=context['recognition_products'],action_clips=len(context['clips']),
           gpu_hours=elapsed/3600,protocol_sha=digest(DEST/'protocol.json')),DEST)


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        score()
