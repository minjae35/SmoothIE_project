"""Use the original development scorers and compare all requested checkpoints."""
from collections import defaultdict
import itertools

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

import eval_object_aware_pair as original
import diagnose_object_aware_sessions as sessions
from eval_instance_aware_retrieval import load_student
from prepare_real_capture_subset import OUT, LOCAL, PREVIOUS
from smoothie.data.transforms import geometry, POLICY_PAD_SQUARE
from summarize_smooth_representation import macro, spread
from train_instance_aware import encode_chunks

ev=original.ev


def paired(a,b):
    point,draw=macro(a-b,[np.arange(len(a))])
    return spread(point,draw)


def cross_condition(z,rows):
    by_cat=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for i,r in enumerate(rows):
        by_cat[r['category']][r['factor'],r['segment']][r['object']].append(i)
    objects=defaultdict(list)
    for contexts in by_cat.values():
        for (f,s),gallery in contexts.items():
            for (fq,sq),query in contexts.items():
                if f==fq or s==sq: continue
                ids=sorted(set(query)&set(gallery))
                if len(ids)<2:continue
                means=ev.unit(np.stack([z[gallery[k]].mean(0) for k in ids]))
                for j,k in enumerate(ids):
                    score=z[query[k]]@means.T
                    delta=score[:,j]-np.delete(score,j,axis=1).max(1)
                    objects[k].append([(delta>0).mean(),delta.mean()])
    return {k:np.mean(v,axis=0) for k,v in sorted(objects.items())}


@torch.inference_mode()
def diagnostics(path):
    cfg=yaml.safe_load((original.DATA/'config.lock.yaml').read_text())
    rows=ev.read(OUT/'loris.json')['rows'];index=[i for i,r in enumerate(rows) if r['role']=='monitor']
    rows=[rows[i] for i in index]
    tokens=F.normalize(torch.tensor(np.load(OUT/'loris_tokens.npy',mmap_mode='r')[index],device='cuda').float(),dim=-1)
    ep=ev.read(OUT/'endpoint.json')['common']
    old=ev.read(PREVIOUS/'endpoint.json')['common']
    paths={'patch_base': original.DEST/'patch_base/model_028.pt','previous_candidate':PREVIOUS/'candidate'/f'model_{old:03}.pt',
           'candidate':OUT/'candidate'/f'model_{ep:03}.pt','control':OUT/'control'/f'model_{ep:03}.pt'}
    banks={'frozen':tokens[:,0].cpu().numpy()}
    hist=load_student(original.AN/'smooth_distill/proposed.pt',torch.device('cuda'),False)
    images=[]
    for r in rows:
        with Image.open(LOCAL/r['path']) as im:images.append(np.asarray(geometry(im.convert('RGB'),POLICY_PAD_SQUARE)))
    banks['proposed']=encode_chunks(hist,np.stack(images),torch.device('cuda'),False).cpu().numpy()
    core=ev.read(PREVIOUS/'evaluation/session_diagnostic.json')['per_object']
    core={'previous_candidate':core['candidate'],'patch_base':core['patch_base'],'frozen':core['frozen']}
    for k,weights in paths.items():
        model=original.Residual(cfg).cuda().eval()
        model.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True))
        banks[k]=model(tokens,'cls_patch').cpu().numpy()
        if k in ('candidate','control'):
            core[k]=sessions.margins(ev.samples('core',model,'cls_patch'),ev.list_sequences())
    values={k:cross_condition(ev.unit(z),rows) for k,z in banks.items()}
    ids=sorted(values['candidate'])
    data={k:np.array([v[i] for i in ids]) for k,v in values.items()}
    ev.dump(path/'loris_monitor.json',dict(metrics=['top1','margin'],condition='object-disjoint convergence monitor',object_ids=ids,per_object=values,
            means={k:v.mean(0) for k,v in data.items()},candidate_minus={k:[paired(a,b) for a,b in zip(data['candidate'].T,v.T)] for k,v in data.items() if k!='candidate'}))
    ev.dump(path/'core_sessions.json',dict(metrics=['margin','top1'],per_object=core,
            means={k:{mode:np.mean(list(d.values()),axis=0) for mode,d in v.items()} for k,v in core.items()}))


def main():
    # Use the unchanged scorer with a separate artifact destination in this process.
    original.OUT=OUT
    original.main()
    path=OUT/'evaluation';result=ev.read(path/'results.json')
    with np.load(original.AN/'abo2000_multiview_diagnosis/features.npz') as bank: labels=bank['dev_labels']
    clips=ev.read(original.AN/'instance_aware/hmdb51_lock.json')['eval']
    families=ev.read(original.DEST/'dev_readout_lock.json')['families']
    prior=original.stat(ev.read(PREVIOUS/'evaluation/candidate.json'),labels,clips,families)
    result['means']['previous_candidate']={k:v[0] for k,v in prior.items()}
    for name in ('candidate','control'):
        vals=original.stat(ev.read(path/(name+'.json')),labels,clips,families)
        result['comparisons'][name]['previous_candidate']={k:spread(p-prior[k][0],d-prior[k][1]) for k,(p,d) in vals.items()}
    ev.dump(path/'results.json',result)
    # Retain paired secondary comparisons against the previous Candidate as well.
    reserve=ev.read(path/'reserve_families.json');prev=ev.read(PREVIOUS/'evaluation/reserve_families.json')
    assert reserve['families']==prev['families'] and reserve['identity_mask']==prev['identity_mask']
    reserve['models']['previous_candidate']=prev['models']['candidate']
    units=ev.read(original.DEST/'abo_secondary_views.json')['rows']
    all_scores=original.summarize_reserve(reserve['models'],units)
    for k,sub in all_scores.items():
        v=np.array(reserve['models']['candidate'][k])-np.array(prev['models']['candidate'][k])
        labels=np.array([r['category'] for r in units])
        if k.startswith('identity'):labels=labels[np.array(reserve['identity_mask'])]
        sub['candidate_minus']['previous_candidate']=spread(*macro(v,[np.flatnonzero(labels==c) for c in np.unique(labels)]))
    ev.dump(path/'reserve_results.json',all_scores)
    diagnostics(path)

if __name__=='__main__':main()
