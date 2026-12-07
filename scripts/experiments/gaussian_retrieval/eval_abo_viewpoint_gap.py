"""Paired one-reference viewpoint-gap evaluation on the original distillation dev spins."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from evaluator_receipts import verify_evaluator_receipt
from cache_anchor_motion import ROOT, choose_families, family_rows, sha256
from pilot_smooth_distill import BlockStudent, normalize_uint8
from pilot_whole_partial import official_crop
from smoothie.data.abo import ROI_AZIMUTHS
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from summarize_smooth_representation import macro

AN = ROOT / 'outputs/smoothie_analysis'
OUT = AN / 'abo_viewpoint_gap'
CACHE = AN / 'vjepa_b/features.npz'
PROTO = ROOT / 'docs/plans/abo_viewpoint_gap.md'
ARMS = ('frozen','control','proposed')
FILES = {'frozen': Path(torch.hub.get_dir())/'checkpoints/dinov2_vitb14_pretrain.pth',
         **{a: AN/'smooth_distill'/f'{a}.pt' for a in ('control','proposed')}}
EXPECTED = {'frozen':'0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73',
            'proposed':'be42e3ca1a6bdfcdae873397bc3f258d7c57c1785ac49d872ca6334b4149a571',
            'control':'fd9458a1121eeb593406bd86427d6247a2f961fc46f1c4c24d548f1de8071240'}


def write(name, data):
    with (OUT/name).open('x') as f:
        json.dump(data, f, allow_nan=False)


def receipt():
    weights = {k:sha256(v) for k,v in FILES.items()}
    assert weights == EXPECTED
    return dict(models=weights, protocol=sha256(PROTO), cache=sha256(CACHE),
                manifest=sha256(OUT/'manifest.json'), evaluator=sha256(Path(__file__)))


def lock():
    rows = family_rows(choose_families()['internal_dev'])
    passed = {r['spin_id']:set(r['passed'])-ROI_AZIMUTHS for r in
              json.loads((ROOT/'outputs/smoothie_train/pair_catalog.json').read_text())['spins']}
    labels = {s:g['product_type'] for g in json.loads((ROOT/'outputs/abo_prep/split.json').read_text())['groups']
              if g['split']=='train' for s in g['spin_ids']}
    assert len({r['family'] for r in rows}) == len(rows) == 64
    for r in rows:
        r['category'] = labels[r['spin_id']]
        r['slots'] = sorted(passed[r['spin_id']])
    for c in sorted({r['category'] for r in rows}):
        ordered = sorted((r for r in rows if r['category']==c),
                         key=lambda r:hashlib.sha256(r['family'].encode()).digest())
        for i,r in enumerate(ordered):
            r['fold'] = i%2
    blocks=[]
    for q in range(72):
        for d in (-1,1):
            near,far = q+d,q+9*d
            members=[i for i,r in enumerate(rows) if {q,near,far}<=set(r['slots'])]
            if members:
                blocks.append(dict(q=q,near=near,far=far,members=members))
    OUT.mkdir(exist_ok=True)
    write('manifest.json',dict(rows=rows,blocks=blocks))
    write('lock.json',receipt())


@torch.inference_mode()
def features(rows, blocks):
    with np.load(CACHE) as cache:
        pos={(str(s),int(j)):i for i,(s,j) in enumerate(zip(cache['spins'],cache['azimuths'],strict=True))}
        keys=sorted({(i,b[k]) for b in blocks for i in b['members'] for k in ('q','near','far')})
        idx=[pos[rows[i]['spin_id'],j] for i,j in keys]
        banks={a:cache[a+'_cls'][idx] for a in ('proposed','frozen')}
    torch.backends.cuda.matmul.allow_tf32=False
    net=BlockStudent().cuda().eval()
    def encode(subset):
        images=np.stack([official_crop(rows[i]['spin_id'],j,rows[i]['square']) for i,j in subset])
        x=normalize_uint8(torch.from_numpy(images).permute(0,3,1,2).contiguous(),torch.device('cuda'))
        return F.normalize(net.encode_cls(x),dim=1).cpu().numpy()
    sent=np.linspace(0,len(keys)-1,8,dtype=int)
    alignment={}
    for a in ('frozen','proposed','control'):
        if a!='frozen':
            net.load_trainable(torch.load(FILES[a],map_location='cpu',weights_only=True)['trainable'])
        if a=='control':
            banks[a]=np.concatenate([encode(keys[i:i+32]) for i in range(0,len(keys),32)])
        else:
            alignment[a]=float((banks[a][sent]*encode([keys[i] for i in sent])).sum(1).min())
            assert alignment[a]>.99999
    output={}
    for a,matrix in banks.items():
        np.testing.assert_allclose(np.linalg.norm(matrix,axis=1),1.,atol=2.e-6)
        output[a]={key:x.astype(np.float64) for key,x in zip(keys,matrix,strict=True)}
    return output,alignment,len(keys)


def score(rows,blocks,bank):
    stats=defaultdict(lambda:defaultdict(list))
    for b in blocks:
        groups=defaultdict(list)
        for i in b['members']:
            groups[rows[i]['category']].append(i)
        for cond in ('near','far'):
            slot=b[cond]
            for group in groups.values():
                if len(group)<2:
                    continue
                ids=[rows[i]['family'] for i in group]
                gallery=np.stack([bank[i,slot] for i in group])
                for i,name in zip(group,ids,strict=True):
                    y=retrieval_scores_tie_aware(bank[i,b['q']][None],[name],gallery,ids)
                    for metric in ('mAP','recall_at_1'):
                        stats[metric,cond][i].append(y[metric])
            cats=sorted(c for c,g in groups.items() if {rows[i]['fold'] for i in g}=={0,1})
            if len(cats)<2:
                continue
            for fold in (0,1):
                ref=np.stack([np.mean([bank[i,slot] for i in groups[c] if rows[i]['fold']!=fold],axis=0) for c in cats])
                ref/=np.linalg.norm(ref,axis=1,keepdims=True)
                for c in cats:
                    for i in groups[c]:
                        if rows[i]['fold']==fold:
                            pred=cats[np.argmax(ref@bank[i,b['q']])]
                            stats['category',cond][i].append(float(pred==c))
    return stats


def effect(point,draw):
    return dict(delta=point,ci95=np.quantile(draw,[.025,.975]).tolist(),lower95=float(np.quantile(draw,.05)))


def run():
    verify_evaluator_receipt(json.loads((OUT/'lock.json').read_text()), receipt())
    if (OUT/'results.json').exists():
        raise FileExistsError('This readout is complete')
    m=json.loads((OUT/'manifest.json').read_text())
    rows,blocks=m['rows'],m['blocks']
    banks,checks,n_features=features(rows,blocks)
    raw={a:score(rows,blocks,banks[a]) for a in ARMS}
    results={}; units={}
    for metric in ('mAP','recall_at_1','category'):
        ids=sorted(raw['frozen'][metric,'near'])
        cats=np.asarray([rows[i]['category'] for i in ids])
        groups=[np.flatnonzero(cats==c) for c in np.unique(cats)] if metric=='category' else [np.arange(len(ids))]
        counts=[len(raw['frozen'][metric,'near'][i]) for i in ids]
        units[metric]=dict(families=[rows[i]['family'] for i in ids],categories=cats.tolist(),trials_per_family=counts,values={})
        summaries={}
        for a in ARMS:
            units[metric]['values'][a]={}
            for k in ('near','far'):
                items=raw[a][metric,k]
                assert sorted(items)==ids and [len(items[i]) for i in ids]==counts
                vals=np.array([np.mean(items[i]) for i in ids])
                units[metric]['values'][a][k]=vals.tolist()
                summaries[a,k]=macro(vals,groups)
        contrasts={}
        for base in ('control','frozen'):
            contrasts[base]={}
            dif={}
            for k in ('near','far'):
                x,s=summaries['proposed',k];y,t=summaries[base,k]
                dif[k]=(x-y,s-t)
                contrasts[base][k]=effect(*dif[k])
            contrasts[base]['interaction']=effect(dif['far'][0]-dif['near'][0],dif['far'][1]-dif['near'][1])
        results[metric]=dict(families=len(ids),categories=len(groups) if metric=='category' else len(set(cats)),
                             trials=sum(counts),means={a:{k:summaries[a,k][0] for k in ('near','far')} for a in ARMS},
                             proposed_minus=contrasts)
    comp=results['mAP']['proposed_minus']
    decision=comp['control']['interaction']['ci95'][0]>0 and all(c['far']['ci95'][0]>.005 for c in comp.values())
    write('per_family.json',units)
    write('results.json',dict(metrics=results,primary_pass=decision,cache_alignment=checks,
                              features_per_model=n_features,blocks=len(blocks),lock=receipt()))


if __name__=='__main__':
    if sys.argv[1:]==['--lock']:
        lock()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit('Use --lock first, then run without arguments.')
