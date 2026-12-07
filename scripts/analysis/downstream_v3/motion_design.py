"""Probe-design exploration for the motion task. Frozen features only, one design split
(probe-training folds 0-5, validation fold 6). Nothing here enters the reported scores."""
import sys
import numpy as np
import torch
import toybox_motion as M
from common import toy_train_index

def direction(logits, y):
    l = logits.mean(1)
    rot = torch.nonzero(y < 6)[:, 0]
    pair = (y[rot] // 2) * 2
    plus = l[rot, pair + 1] > l[rot, pair]
    return (plus == (y[rot] % 2 == 1)).float().mean().item()

def run(feature, kind, stride, epochs, T):
    M.T, M.EPOCHS = T, epochs
    rows = toy_train_index()
    fold_of = M.object_folds(rows)
    fold = np.array([fold_of[r["object"]] for r in rows])
    y = torch.tensor([M.CLASSES.index(r["motion"]) for r in rows]).cuda()
    start = torch.tensor([r["start"] for r in rows]).cuda()
    n = torch.tensor([r["n"] for r in rows]).cuda()
    x = M.load_features("frozen", feature)
    tr = torch.from_numpy(np.flatnonzero(fold != 6)).cuda()
    va = torch.from_numpy(np.flatnonzero(fold == 6)).cuda()
    mu, sd = x.float().mean(0), x.float().std(0).clamp_min(1e-6)
    model = M.train_probe(x, start[tr], n[tr], y[tr], stride, "ordered", kind, 0, mu, sd, True)
    out = []
    for ix in (tr, va):
        f = M.predict(model, x, start[ix], n[ix], stride, "ordered", mu, sd)
        r = M.predict(model, x, start[ix], n[ix], stride, "ordered", mu, sd, reverse=True)
        out.append(0.5 * (direction(f, y[ix]) + direction(r, M.FLIP.cuda()[y[ix]])))
    print(f"{feature} {kind} stride={stride} epochs={epochs} T={T}: direction train {out[0]:.3f} val {out[1]:.3f}", flush=True)

if __name__ == "__main__":
    for spec in sys.argv[1:]:
        f, k, s, e, t = spec.split(":")
        run(f, k, int(s), int(e), int(t))
