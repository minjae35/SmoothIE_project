"""CPU-only endpoint diagnostic. Run with PYTHONPATH=src:scripts:scripts/analysis."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from eval_smooth_representation_main import prepare_readout
from readout_data import list_sequences
from summarize_smooth_representation import video
from smoothie.data.core50 import DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "outputs/smoothie_analysis"
RUN = AN / "formation_ssl_ms_exploratory"
EV = RUN / "evaluation"
ARMS = ("C", "M", "S")


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected, path


def draws(n):
    indices = np.random.default_rng(0).integers(n, size=(10000, n))
    counts = np.zeros((10001, n), dtype=float)
    counts[0] = 1
    np.add.at(counts, (np.arange(1, len(counts))[:, None], indices), 1)
    return counts / n


def interval(values):
    assert np.isfinite(values).all()
    return dict(point=float(values[0]), ci95=np.quantile(values[1:], [.025, .975]).tolist())


def distances(x, y):
    # Half squared chord; identical to cosine distance on the unit sphere.
    return ((x*x).sum(1)[:, None] + (y*y).sum(1)[None, :]) / 2 - x @ y.T


def between(centers, weights, same):
    # Reweight both endpoints of the dyad using the same family draws. Exclude self.
    dis = distances(centers, centers)
    weight = ((weights @ same) * weights).sum(1)
    return ((weights @ (dis * same)) * weights).sum(1) / weight


def abo_stats(arm, rows, windows, panels, labels, w):
    with np.load(EV / f"{arm}_abo.npz") as f:
        z = f["dev"].astype(np.float64)
        shifted = f["shifted"].astype(np.float64)
    assert np.max(np.abs(np.linalg.norm(z, axis=2) - 1)) < 1e-5
    idx = {r["spin_id"]: i for i, r in enumerate(rows)}
    ids = np.array([idx[win["spin_id"]] for win in windows])
    steps = z[ids[:, None], [win["slots"][:5] for win in windows]]
    assert steps.shape == shifted.shape
    clean_delta, shifted_delta = np.diff(steps,axis=1), np.diff(shifted,axis=1)
    cn = np.linalg.norm(clean_delta,axis=2)
    sn = np.linalg.norm(shifted_delta,axis=2)
    assert np.all(np.minimum(cn,sn)>1e-6)
    agreement = (clean_delta*shifted_delta).sum(2)/(cn*sn)
    angle_cos = np.bincount(ids,weights=agreement.mean(1))/np.bincount(ids)
    d5 = (clean_delta**2).sum(2).mean(1) / 2
    local = np.bincount(ids, weights=d5) / np.bincount(ids)
    d90 = np.array(panels['raw'][arm]['d90'])
    assert np.all(d90 > 0)
    centers = z.mean(1)
    distinct = ~np.eye(len(z), dtype=bool)
    cmean = w @ centers
    scatter = w @ (z*z).sum(2).mean(1) - (cmean*cmean).sum(1)
    return dict(clean_shifted_edge_cosine=w @ angle_cos, d5=w @ local, d90=w @ d90, d5_per_family=local, d90_per_family=d90,
                scatter=scatter, centroid_distance=between(centers,w,distinct),
                within_category_centroid_distance=between(centers,w,distinct & (labels[:, None] == labels)))


def core_stats(arm, seq):
    with np.load(EV / f"{arm}_retrieval.npz") as f:
        z = f["clean"].astype(np.float64)
    # Average all cosine distances exactly via dot products of unnormalized means.
    pos = 0
    means = {}
    for s in seq:
        end = pos + len(s['paths'])
        means[s['category'], s['object_id'], s['session']] = z[pos:end].mean(0)
        pos = end
    assert pos == len(z)
    pairs = sorted({k[:2] for k in means})
    same, other = [], []
    for cat, obj in pairs:
        query = np.mean([means[cat,obj,s] for s in DEV_QUERY_SESSIONS], axis=0)
        same.append(1-query @ means[cat,obj,DEV_GALLERY_SESSION])
        neg = [means[c,o,DEV_GALLERY_SESSION] for c,o in pairs if c==cat and o!=obj]
        other.append(1-query @ np.mean(neg, axis=0))
    w = draws(len(pairs))
    same, other = w @ same, w @ other
    return dict(same=same, different=other, margin=other-same, relative_margin=1-same/other)


def action_stats(arm, lock):
    z = np.load(EV / f"{arm}_video.npy").astype(np.float64).reshape(-1, 8, 768)
    n = len(lock['fit'])
    assert len(z)==n+len(lock['eval'])
    # Same two four-frame means as the existing HMDB51 readout.
    x = np.concatenate((z[:,:4].mean(1),z[:,4:].mean(1)),axis=1)
    dis = distances(x[n:],x[:n]) / 2
    fit = np.array([r['class'] for r in lock['fit']])
    truth = np.array([r['class'] for r in lock['eval']])
    cats = np.unique(fit)
    means = np.stack([dis[:,fit==c].mean(1) for c in cats],axis=1)
    same = means[np.arange(len(truth)),np.searchsorted(cats,truth)]
    other = (means.sum(1)-same)/(len(cats)-1)
    def pooled(val):
        pt,bs = video(val,lock['eval'])
        return np.r_[pt,bs]
    same, other = pooled(same), pooled(other)
    return dict(same=same, different=other, margin=other-same, relative_margin=1-same/other)


def summarize(panel):
    return {arm:{metric:interval(x) for metric,x in entry.items()} for arm,entry in panel.items()}


def main():
    receipt = read(EV/"feature_receipt_baseline.json") | read(EV/"feature_receipt_final.json")
    training = read(RUN/"comparison_result.json")['training']
    for arm in ARMS:
        verify(RUN/f"{arm}.pt",training[arm]['checkpoint_sha256'])
        for suffix in ("abo.npz","retrieval.npz","video.npy"):
            name=f"{arm}_{suffix}"
            verify(EV/name,receipt[name])
    rows,_,windows,_ = prepare_readout()
    panel = read(EV/"per_unit.json")
    assert [r['family'] for r in rows]==panel['families']
    cats = {s:g['product_type'] for g in read(ROOT/'outputs/abo_prep/split.json')['groups'] for s in g['spin_ids']}
    labels = np.array([cats[r['spin_id']] for r in rows])
    w = draws(len(rows))
    geom = read(EV/"geometry.json")['geometry']['clean']['arms']
    data = {a:abo_stats(a,rows,windows,panel,labels,w) for a in ARMS}
    ref = data['C']
    for a,r in data.items():
        assert abs(r['d5'][0]-geom[a]['d5']['point'])<2e-7
        for normalizer in ('d90','scatter'):
            r['d5_matched_'+normalizer] = r['d5'] * (ref[normalizer]/r[normalizer])
        r['d5_matched_family_d90'] = w @ (r['d5_per_family'] * ref['d90_per_family']/r['d90_per_family'])
        for n in ('d5','d5_matched_d90','d5_matched_scatter','d5_matched_family_d90','centroid_distance','within_category_centroid_distance'):
            r[n+'_ratio_to_C'] = r[n]/(ref['d5'] if n.startswith('d5') else ref[n])
    for r in data.values():
        del r['d5_per_family'],r['d90_per_family']
    seq = list_sequences()
    hm = read(AN/'instance_aware/hmdb51_lock.json')
    core = {a:core_stats(a,seq) for a in ARMS}
    action = {a:action_stats(a,hm) for a in ARMS}
    paired = {}
    for name, vals in [('abo',data),('core50',core),('hmdb51',action)]:
        paired[name]={f'{b}_minus_{a}':{k:interval(vals[b][k]-vals[a][k]) for k in vals[a]} for a,b in combinations(ARMS,2)}
    pred={}
    for mode in ('ordered','shuffled_past','shuffled_sequence'):
        pred[mode]={}
        for a in ARMS:
            v=panel['predictability'][a][mode]
            pred[mode][a] = dict(top1_gain=interval(w @ v['gain']), error_ratio_to_copy=interval((w @ v['q_error'])/(w @ v['copy_error'])))
    return dict(scope='Exploratory, conditional on existing registered development panels; seed 0. RMS/chord matching is an analytic counterfactual without re-normalizing transformed vectors or changing readouts.',
                units=dict(abo_families=len(rows),geometry_windows=len(windows),distinct_abo_category_matched_dyads=int(np.triu(labels[:,None]==labels,1).sum()),
                           core50_objects=len({s['object_id'] for s in seq}),hmdb51_eval=len(hm['eval'])),
                paired_bootstrap='10,000 seed-zero draws. ABO family dyads reweight both endpoints. CORe50 objects conditional on fixed galleries; HMDB51 within-class source blocks conditional on fixed fit clips.',
                abo=summarize(data),core50=summarize(core),hmdb51=summarize(action),contrasts=paired,prediction=pred)


if __name__=='__main__':
    result=main()
    target=RUN/'range_diagnostic.json'
    temp=target.with_suffix('.pending')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temp.replace(target)
