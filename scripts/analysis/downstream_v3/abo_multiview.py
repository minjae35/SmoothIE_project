"""Multiview object category recognition on ABO turntable spins with frozen encoders.

Task: predict the product type of an object from K views taken DELTA degrees apart.
All three encoders share the folds, the probes and every probe hyper-parameter rule.

Readouts
  linear : multinomial logistic regression on single views; the K-view prediction is the
           mean of the K logit vectors (identical to classifying the mean feature).
  knn    : hyper-parameter-free cosine kNN (k=20, T=0.07) of the mean K-view feature
           against single views of the probe-training objects.
  set    : a learned fusion probe (one self-attention layer over the unordered view set).

Usage: abo_multiview.py <feature: pooled|cls> [--set]
"""

import glob
import gzip
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

from common import ARMS, FEAT, OUT, read, write

MIN_CLASS = 20
FOLDS = 5
KS = (1, 2, 3, 4, 6, 8, 12)
DELTAS = (5, 10, 15, 30, 45, 60, 90, 120, 180)
GRID = [(k, d) for k in KS for d in DELTAS if (k == 1 and d == 5) or (k > 1 and k * d <= 360)]
PRIMARY = [(1, 5), (4, 5), (4, 90), (12, 30)]
DECAYS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
DRAWS = 10000


def families(spins):
    rec = defaultdict(lambda: dict(brands=set(), numbers=set(), types=set()))
    for f in sorted(glob.glob("/workspace/datasets/ABO/abo_meta/listings/metadata/*.json.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                s = r.get("spin_id")
                if not s:
                    continue
                rec[s]["brands"] |= {b["value"].strip().lower() for b in r.get("brand", [])}
                rec[s]["numbers"] |= {b["value"] for b in r.get("model_number", [])}
                rec[s]["types"] |= {b["value"] for b in r.get("product_type", [])}
    out = []
    for s in spins:
        d = rec[s["spin_id"]]
        if len(d["brands"]) == len(d["numbers"]) == len(d["types"]) == 1:
            out.append("|".join(next(iter(d[k])) for k in ("brands", "numbers", "types")))
        else:
            out.append("singleton:" + s["spin_id"])
    return np.array(out)


def fit_linear(x, y, n_class, decay, steps=300):
    """Full-batch L-BFGS multinomial logistic regression with L2 penalty `decay`."""
    w = torch.zeros(x.shape[1], n_class, device="cuda", requires_grad=True)
    b = torch.zeros(n_class, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=steps, history_size=20, tolerance_grad=1e-6,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + 0.5 * decay * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def fuse(per_view):
    """per_view: objects x 72 x C -> dict[(K, DELTA)] objects x 72 starts x C (mean over views)."""
    out = {}
    for k, d in GRID:
        step = d // 5
        acc = torch.zeros_like(per_view)
        for i in range(k):
            acc += torch.roll(per_view, -i * step, dims=1)
        out[k, d] = acc / k
    return out


def knn_predict(query, bank, bank_y, n_class, k=20, temp=0.07):
    out = []
    for q in F.normalize(query, dim=-1).split(2048):
        val, idx = (q @ bank.T).topk(k, dim=-1)
        votes = torch.zeros(len(q), n_class, device="cuda")
        votes.scatter_add_(1, bank_y[idx], (val / temp).exp())
        out.append(votes.argmax(1))
    return torch.cat(out)


class SetProbe(nn.Module):
    def __init__(self, n_class, dim=256):
        super().__init__()
        self.inp = nn.Linear(768, dim)
        self.layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_class)

    def forward(self, x):
        return self.head(self.norm(self.layer(self.inp(x)).mean(1)))


def train_set_probe(x, y, n_class, seed, epochs=40):
    """x: objects x 72 x 768 on GPU. One random (K, DELTA, start) view set per object per step."""
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    model = SetProbe(n_class).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    steps = epochs * (len(x) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(steps):
        k, d = GRID[rng.integers(len(GRID))]
        obj = torch.randint(len(x), (256,), device="cuda", generator=g)
        start = torch.randint(72, (256,), device="cuda", generator=g)
        views = (start[:, None] + torch.arange(k, device="cuda")[None] * (d // 5)) % 72
        loss = F.cross_entropy(model(x[obj[:, None], views]), y[obj])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


@torch.inference_mode()
def eval_set_probe(model, x, starts):
    out = {}
    for k, d in GRID:
        views = (starts[:, None] + torch.arange(k, device="cuda")[None] * (d // 5)) % 72  # S x K
        batch = x[:, views]  # objects x S x K x 768
        logits = model(batch.flatten(0, 1)).reshape(len(x), len(starts), -1)
        out[k, d] = logits.argmax(-1)
    return out


def cluster_bootstrap(score, fam, cls, rng):
    """score: objects x columns. Resample families within class; returns micro and macro draws."""
    fam_ids, fam_inv = np.unique(fam, return_inverse=True)
    fam_cls = np.array([cls[fam_inv == i][0] for i in range(len(fam_ids))])
    members = [np.flatnonzero(fam_inv == i) for i in range(len(fam_ids))]
    fam_sum = np.stack([score[m].sum(0) for m in members])
    fam_n = np.array([len(m) for m in members])
    classes = np.unique(cls)
    by_class = [np.flatnonzero(fam_cls == c) for c in classes]
    micro = np.empty((DRAWS, score.shape[1]))
    macro = np.empty((DRAWS, score.shape[1]))
    for d in range(DRAWS):
        tot, n, per = 0.0, 0, []
        for g in by_class:
            ix = rng.choice(g, len(g))
            s, m = fam_sum[ix].sum(0), fam_n[ix].sum()
            tot, n = tot + s, n + m
            per.append(s / m)
        micro[d], macro[d] = tot / n, np.mean(per, axis=0)
    return micro, macro


def summarise(correct, fam, cls, rng):
    """correct: dict arm -> objects x cells (fraction of the starts classified correctly)."""
    cols = np.concatenate([correct[a] for a in ARMS], 1)
    n = correct[ARMS[0]].shape[1]
    micro, macro = cluster_bootstrap(cols, fam, cls, rng)
    classes = np.unique(cls)
    out = {}
    for name, draws, point in (
        ("micro", micro, cols.mean(0)),
        ("macro", macro, np.mean([cols[cls == c].mean(0) for c in classes], axis=0)),
    ):
        res = {}
        for j, a in enumerate(ARMS):
            res[a] = dict(mean=point[j * n:(j + 1) * n].tolist(),
                          lo=np.quantile(draws[:, j * n:(j + 1) * n], 0.025, 0).tolist(),
                          hi=np.quantile(draws[:, j * n:(j + 1) * n], 0.975, 0).tolist())
        for a, b in ((1, 0), (2, 0), (2, 1)):
            dd = draws[:, a * n:(a + 1) * n] - draws[:, b * n:(b + 1) * n]
            pt = point[a * n:(a + 1) * n] - point[b * n:(b + 1) * n]
            p = 2 * np.minimum((dd <= 0).mean(0), (dd >= 0).mean(0)).clip(1 / DRAWS, 1)
            res[f"{ARMS[a]}-{ARMS[b]}"] = dict(mean=pt.tolist(), lo=np.quantile(dd, 0.025, 0).tolist(),
                                               hi=np.quantile(dd, 0.975, 0).tolist(), p_boot=p.clip(max=1).tolist())
        out[name] = res
    return out


def main(feature, with_set):
    spins = read(FEAT / "abo_index.json")
    fam_all = families(spins)
    label_all = np.array([s["product_type"] for s in spins])
    counts = Counter(label_all)
    classes = sorted(c for c, n in counts.items() if n >= MIN_CLASS)
    keep = np.flatnonzero(np.isin(label_all, classes))
    fam, cls = fam_all[keep], label_all[keep]
    y = np.array([classes.index(c) for c in cls])
    # A family with members in several classes would break stratification; none is expected.
    assert all(len(set(cls[fam == f])) == 1 for f in np.unique(fam))
    folds = np.full(len(keep), -1)
    for i, (_, te) in enumerate(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(keep, y, fam)):
        folds[te] = i
    feats = {}
    for a in ARMS:
        with np.load(FEAT / f"abo_{a}.npz") as f:
            feats[a] = torch.from_numpy(f[feature][keep]).cuda()
    yt = torch.from_numpy(y).cuda()
    cells = [f"K={k},D={d}" for k, d in GRID]
    correct = {r: {a: np.zeros((len(keep), len(GRID))) for a in ARMS} for r in ("linear", "knn")}
    if with_set:
        correct["set"] = {a: np.zeros((len(keep), len(GRID))) for a in ARMS}
    chosen = {a: [] for a in ARMS}
    starts = torch.arange(0, 72, 6, device="cuda")
    for fold in range(FOLDS):
        te = np.flatnonzero(folds == fold)
        tr = np.flatnonzero(folds != fold)
        # Inner selection split: one fifth of the probe-training families.
        inner = next(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(tr, y[tr], fam[tr]))
        fit, val = tr[inner[0]], tr[inner[1]]
        for a in ARMS:
            x = feats[a]
            mu = x[tr].reshape(-1, 768).mean(0)
            sd = x[tr].reshape(-1, 768).std(0).clamp_min(1e-6)

            def prep(ix):
                return ((x[ix] - mu) / sd)

            best = None
            for decay in DECAYS:
                w, b = fit_linear(prep(fit).reshape(-1, 768), yt[fit].repeat_interleave(72), len(classes), decay)
                pred = (prep(val) @ w + b).argmax(-1).cpu().numpy()  # single views
                hit = (pred == y[val][:, None]).mean(1)
                macro = np.mean([hit[y[val] == c].mean() for c in np.unique(y[val])])
                if best is None or macro > best[0]:
                    best = (macro, decay)
            chosen[a].append(best[1])
            w, b = fit_linear(prep(tr).reshape(-1, 768), yt[tr].repeat_interleave(72), len(classes), best[1])
            fused = fuse(prep(te) @ w + b)
            for j, cell in enumerate(GRID):
                correct["linear"][a][te, j] = (fused[cell].argmax(-1) == yt[te][:, None]).float().mean(1).cpu().numpy()
            bank = F.normalize(x[tr][:, ::3].reshape(-1, 768), dim=-1)
            bank_y = yt[tr].repeat_interleave(24)
            fz = fuse(x[te])
            for j, cell in enumerate(GRID):
                q = fz[cell]
                pred = knn_predict(q.reshape(-1, 768), bank, bank_y, len(classes)).reshape(len(te), 72)
                correct["knn"][a][te, j] = (pred == yt[te][:, None]).float().mean(1).cpu().numpy()
            if with_set:
                acc = np.zeros((len(te), len(GRID)))
                for seed in range(3):
                    model = train_set_probe(prep(tr), yt[tr], len(classes), seed)
                    pred = eval_set_probe(model, prep(te), starts)
                    for j, cell in enumerate(GRID):
                        acc[:, j] += (pred[cell] == yt[te][:, None]).float().mean(1).cpu().numpy() / 3
                correct["set"][a][te] = acc
        print("fold", fold, {a: chosen[a][-1] for a in ARMS}, flush=True)
    rng = np.random.default_rng(0)
    result = dict(
        feature=feature,
        classes={c: int(counts[c]) for c in classes},
        objects=int(len(keep)),
        objects_dropped_rare_class=int(len(spins) - len(keep)),
        families=int(len(np.unique(fam))),
        folds=FOLDS,
        fold_sizes=np.bincount(folds).tolist(),
        split_of_origin=dict(Counter(spins[i]["split"] for i in keep)),
        cells=cells,
        primary_cells=[f"K={k},D={d}" for k, d in PRIMARY],
        chosen_decay=chosen,
        chance_micro=float(max(Counter(y).values()) / len(y)),
        readouts={r: summarise(c, fam, y, rng) for r, c in correct.items()},
    )
    # Fusion gain over a single view, and its between-encoder difference.
    base = {r: {a: c[a] - c[a][:, :1] for a in ARMS} for r, c in correct.items()}
    result["gain_over_single_view"] = {r: summarise(c, fam, y, rng) for r, c in base.items()}
    write(OUT / f"abo_multiview_{feature}{'_set' if with_set else ''}.json", result)
    np.savez(OUT / f"abo_multiview_{feature}{'_set' if with_set else ''}_per_object.npz",
             spin=np.array([spins[i]["spin_id"] for i in keep]), family=fam, label=cls, fold=folds,
             **{f"{r}|{a}": c[a] for r, c in correct.items() for a in ARMS})
    for r in correct:
        m = result["readouts"][r]["macro"]
        print(r)
        for j, cell in enumerate(cells):
            print(f"  {cell:10s}", " ".join(f"{m[a]['mean'][j]:.4f}" for a in ARMS),
                  "| gc-fz %+.4f [%+.4f,%+.4f]" % (m["gc_v3-frozen"]["mean"][j], m["gc_v3-frozen"]["lo"][j], m["gc_v3-frozen"]["hi"][j]))


if __name__ == "__main__":
    main(sys.argv[1], "--set" in sys.argv)
