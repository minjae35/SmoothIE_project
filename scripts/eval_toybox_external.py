"""Sealed single-image distillation comparison on Toybox transformation clips."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from fetch_toybox_external import OUT, ROOT, manifest, path, sha, valid_file
from pilot_smooth_distill import BlockStudent, normalize_uint8
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.metrics.trajectory import window_scores, paired_excess_deg, log_speed_jerk
from summarize_smooth_representation import macro

MODELS = ('frozen', 'control', 'proposed')
CHECKPOINTS = {
    'frozen': '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73',
    'proposed': 'be42e3ca1a6bdfcdae873397bc3f258d7c57c1785ac49d872ca6334b4149a571',
    'control': 'fd9458a1121eeb593406bd86427d6247a2f961fc46f1c4c24d548f1de8071240',
}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


@torch.inference_mode()
def encode(names):
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = Path(torch.hub.get_dir()) / 'checkpoints/dinov2_vitb14_pretrain.pth'
    paths = {m: ROOT / 'outputs/smoothie_analysis/smooth_distill' / (m+'.pt') for m in MODELS[1:]}
    assert sha(frozen) == CHECKPOINTS['frozen']
    assert all(sha(p) == CHECKPOINTS[m] for m, p in paths.items())
    net = BlockStudent().to(device).eval()
    banks = {}
    for model in MODELS:
        if model != 'frozen':
            state = torch.load(paths[model], map_location='cpu', weights_only=True)
            net.load_trainable(state['trainable'])
        batches = []
        for i in range(0, len(names), 48):
            images = []
            for name in names[i:i+48]:
                with Image.open(path(name)) as im:
                    images.append(np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC)))
            x = torch.from_numpy(np.stack(images)).permute(0,3,1,2)
            batches.append(normalize(net.encode_cls(normalize_uint8(x, device)), dim=1).cpu().numpy())
        bank = np.concatenate(batches)
        assert np.isfinite(bank).all()
        banks[model] = dict(zip(names, bank.astype(np.float64), strict=True))
    return banks


def direction(seq, reference):
    out = {k: [] for k in ('fine','fixed_excess','jerk')}
    for i in range(3):
        points = seq[i:i+5]
        a, b = window_scores(points), window_scores(reference[i:i+5])
        jerk = log_speed_jerk(points)
        if a is None or b is None or jerk is None:
            out['fine'].append(np.nan); out['fixed_excess'].append(np.nan); out['jerk'].append(np.nan)
        else:
            out['fine'].append(a['alpha_h'])
            out['fixed_excess'].append(paired_excess_deg(a['alpha_h'], b['alpha_coarse']))
            out['jerk'].append(jerk)
    return {k: np.array(v) for k,v in out.items()}


def predict(seq):
    pred, copy = [], []
    for i in range(3):
        for w in (seq[i:i+5], seq[i:i+5][::-1]):
            for result,q in [(pred,unit(3*w[2]-2*w[1])),(copy,w[2])]:
                delta = q @ (w[4]-w[0])
                result.append(0.5 if abs(delta)<1.e-12 else float(delta>0))
    return np.mean(pred),np.mean(copy)


def assess(data,banks):
    refs, queries = ([r for r in data['rows'] if r['role']==role] for role in ('ref','query'))
    cats = sorted({r['category'] for r in refs})
    labels = np.array([r['category'] for r in queries])
    groups = [np.flatnonzero(labels==c) for c in cats]
    scores = {m: [] for m in MODELS}
    structure = {}
    for m,bank in banks.items():
        def matrix(keys):
            return np.stack([bank[k] for k in keys])
        prototypes = unit(np.stack([matrix(r['rxplus']).mean(0) for r in refs]))
        ref_labels = np.array([r['category'] for r in refs])
        categories = unit(np.stack([prototypes[ref_labels==c].mean(0) for c in cats]))
        query_matrix = matrix([k for r in queries for k in r['ryplus']])
        sv = np.linalg.svd(query_matrix-query_matrix.mean(0), compute_uv=False)**2
        prob = sv[sv>0]/sv.sum()
        structure[m] = dict(rank=float(np.exp(-prob@np.log(prob))),variance=float(sv.sum()/(len(query_matrix)-1)))
        for row in queries:
            q = matrix(row['ryplus'])
            seq = matrix(row['series'])
            peers = [s for s in queries if s['category']==row['category']]
            gallery = matrix([k for s in peers for k in s['rxplus']])
            ids = [s['id'] for s in peers for _ in s['rxplus']]
            ret = retrieval_scores_tie_aware(q,[row['id']]*len(q),gallery,ids)
            ordered,copy = predict(seq)
            seed = int(hashlib.sha256((row['category']+'/'+row['id']).encode()).hexdigest()[:8],16)
            shuffled,_ = predict(seq[np.random.default_rng(seed).permutation(len(seq))])
            frozen_seq = np.stack([banks['frozen'][k] for k in row['series']])
            scores[m].append(dict(map=ret['mAP'], r1=ret['recall_at_1'],
                category=float(cats[(q@categories.T).mean(0).argmax()]==row['category']),
                nearest=float(ref_labels[(q.mean(0)@prototypes.T).argmax()]==row['category']),
                distance=float((1-(seq[1:]*seq[:-1]).sum(1)).mean()),
                ordered=ordered, shuffled=shuffled, copy=copy, gain=ordered-copy,
                ordered_minus_shuffled=ordered-shuffled, **direction(seq,frozen_seq)))
    valid = 0
    for i in range(len(queries)):
        keep = np.all([np.isfinite(scores[m][i]['jerk']) for m in MODELS],axis=0)
        valid += int(keep.sum())
        if not keep.any():
            raise RuntimeError('Direction has no shared windows for object; withhold endpoint')
        for m in MODELS:
            for k in ('jerk','fixed_excess','fine'):
                scores[m][i][k] = float(scores[m][i][k][keep].mean())
    stats = {m:{k:macro(np.array([s[k] for s in scores[m]]),groups) for k in scores[m][0]} for m in MODELS}
    effects = {}
    for base in ('frozen','control'):
        effects[base] = {}
        for k,(point,draw) in stats['proposed'].items():
            y,other = stats[base][k]
            dif = draw-other
            effects[base][k] = dict(delta=point-y, ci95=np.quantile(dif,[.025,.975]).tolist(),
                                    lower95=float(np.quantile(dif,.05)),upper95=float(np.quantile(dif,.95)))
    return dict(means={m:{k:v[0] for k,v in metrics.items()} for m,metrics in stats.items()},
                effects=effects, structure=structure, valid_windows=valid, comparisons='gallery conditional',
                cross_clip_joint_margin_pass=all(effects[b]['map']['ci95'][0]>.005 for b in effects)), scores


def main():
    data=manifest()
    if (OUT/'results.json').exists():
        raise FileExistsError('The sealed evaluation is complete')
    names=sorted(data['frames'])
    assert all(valid_file(k,data['frames'][k][-1]) for k in names)
    result,scores=assess(data,encode(names))
    result.update(lock=json.loads((OUT/'lock.json').read_text()),model_sha256=CHECKPOINTS,
                  evaluator_sha256=sha(Path(__file__)),acquired_images=len(names))
    (OUT/'per_object.json').write_text(json.dumps(dict(objects=[(r['category'],r['id']) for r in data['rows']
                                                                  if r['role']=='query'],scores=scores),allow_nan=False))
    (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
