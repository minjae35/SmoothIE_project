"""Sensitivity of the ABO linear probe to the L2 range (patch-mean readout).

The main run selects the L2 strength from 1e-6 ... 1e-2 and the upper edge was chosen
in several folds. This script (a) scores every encoder at each fixed strength of a
wider range and (b) repeats the inner-validation selection over that wider range.
Same objects, folds, standardisation and view fusion as abo_multiview.py.
"""

from collections import Counter

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from abo_multiview import FOLDS, GRID, MIN_CLASS, PRIMARY, families, fit_linear, fuse, summarise
from common import ARMS, FEAT, OUT, read, write

WIDE = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def main():
    spins = read(FEAT / "abo_index.json")
    fam_all = families(spins)
    label_all = np.array([s["product_type"] for s in spins])
    counts = Counter(label_all)
    classes = sorted(c for c, n in counts.items() if n >= MIN_CLASS)
    keep = np.flatnonzero(np.isin(label_all, classes))
    fam, cls = fam_all[keep], label_all[keep]
    y = np.array([classes.index(c) for c in cls])
    folds = np.full(len(keep), -1)
    for i, (_, te) in enumerate(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(keep, y, fam)):
        folds[te] = i
    yt = torch.from_numpy(y).cuda()
    names = [f"decay={d:g}" for d in WIDE] + ["selected(wide range)"]
    correct = {n: {a: np.zeros((len(keep), len(GRID))) for a in ARMS} for n in names}
    chosen = {a: [] for a in ARMS}
    for a in ARMS:
        with np.load(FEAT / f"abo_{a}.npz") as f:
            x = torch.from_numpy(f["pooled"][keep]).cuda()
        for fold in range(FOLDS):
            te, tr = np.flatnonzero(folds == fold), np.flatnonzero(folds != fold)
            inner = next(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(tr, y[tr], fam[tr]))
            fit, val = tr[inner[0]], tr[inner[1]]
            mu = x[tr].reshape(-1, 768).mean(0)
            sd = x[tr].reshape(-1, 768).std(0).clamp_min(1e-6)

            def prep(ix):
                return (x[ix] - mu) / sd

            val_macro, scores = [], []
            for decay in WIDE:
                w, b = fit_linear(prep(fit).reshape(-1, 768), yt[fit].repeat_interleave(72), len(classes), decay)
                hit = ((prep(val) @ w + b).argmax(-1).cpu().numpy() == y[val][:, None]).mean(1)
                val_macro.append(np.mean([hit[y[val] == c].mean() for c in np.unique(y[val])]))
                w, b = fit_linear(prep(tr).reshape(-1, 768), yt[tr].repeat_interleave(72), len(classes), decay)
                fused = fuse(prep(te) @ w + b)
                s = np.stack([(fused[c].argmax(-1) == yt[te][:, None]).float().mean(1).cpu().numpy() for c in GRID], 1)
                correct[f"decay={decay:g}"][a][te] = s
                scores.append(s)
            pick = int(np.argmax(val_macro))
            chosen[a].append(WIDE[pick])
            correct["selected(wide range)"][a][te] = scores[pick]
            print(a, fold, "selected", WIDE[pick], flush=True)
    rng = np.random.default_rng(0)
    cells = [f"K={k},D={d}" for k, d in GRID]
    result = dict(decays=list(WIDE), cells=cells, primary_cells=[f"K={k},D={d}" for k, d in PRIMARY],
                  chosen_decay=chosen, settings={n: summarise(c, fam, y, rng)["macro"] for n, c in correct.items()})
    write(OUT / "abo_decay_sensitivity.json", result)
    ix = [cells.index(c) for c in result["primary_cells"]]
    for n in names:
        m = result["settings"][n]
        print(f"{n:22s}", " | ".join(
            "%.2f %+.2f [%+.2f,%+.2f]" % (100 * m["frozen"]["mean"][j], 100 * m["gc_v3-frozen"]["mean"][j],
                                          100 * m["gc_v3-frozen"]["lo"][j], 100 * m["gc_v3-frozen"]["hi"][j]) for j in ix),
            "| neg-CI cells", int(np.sum(np.array(m["gc_v3-frozen"]["hi"]) < 0)))


if __name__ == "__main__":
    main()
