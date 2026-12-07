"""Motion (transformation) recognition on Toybox clips with frozen per-frame features.

Nine classes: rotation about x, y, z in each direction (rx-/rx+/ry-/ry+/rz-/rz+) and
translation along x, y, z (tx/ty/tz). Rotation direction is defined only by temporal order:
reversing a clip turns rx+ into rx-. The probe sees T frame features sampled every
`stride` frames (source rate 6 fps).

Conditions (same probe, same training recipe, same folds for all encoders)
  ordered  : frames in temporal order
  shuffled : the same frames in a random order (order destroyed, multi-frame appearance kept)
  single   : one frame
Extra tests on the ordered probe: time-reversed test windows, and the 24 held-out ryplus
clips of objects that no encoder was trained on.

Protocols
  natural : clips as recorded.
  sym     : time-symmetrised. During probe training every window is played backwards with
            probability 1/2 and a reversed rotation takes the opposite label; every test
            window is scored both forwards and backwards. Each set of frames then carries
            both direction labels equally often, so an order-blind predictor is at 50%
            on direction by construction.

Usage: toybox_motion.py <arm> <feature: pooled|cls|grid> <probe: tfm|gru> <strides, e.g. 1,2,4,6> <natural|sym>
"""

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import FEAT, OUT, toy_train_index

CLASSES = ("rxminus", "rxplus", "ryminus", "ryplus", "rzminus", "rzplus", "tx", "ty", "tz")
FLIP = torch.tensor([1, 0, 3, 2, 5, 4, 6, 7, 8])
T = 16
FOLDS = 7
SEEDS = 3
WINDOWS = 8
EPOCHS = 100
BATCH = 64


def object_folds(rows):
    """Seven object-disjoint folds, three objects of every category in each."""
    objects = sorted({r["object"] for r in rows})
    rng = np.random.default_rng(0)
    fold = {}
    for cat in sorted({o.split("/")[0] for o in objects}):
        members = [o for o in objects if o.startswith(cat + "/")]
        assert len(members) == 21
        for i, j in enumerate(rng.permutation(21)):
            fold[members[j]] = i % FOLDS
    return fold


class Probe(nn.Module):
    def __init__(self, dim_in, kind, steps, dim=256):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(dim_in, dim)
        self.drop = nn.Dropout(0.1)
        if kind == "tfm":
            self.pos = nn.Parameter(torch.zeros(1, steps, dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.1, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, 2)
        else:
            self.body = nn.GRU(dim, dim, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, len(CLASSES))

    def forward(self, x):
        h = self.drop(self.inp(x))
        if self.kind == "tfm":
            h = self.body(h + self.pos[:, : h.shape[1]]).mean(1)
        else:
            h = self.body(h)[1][-1]
        return self.head(self.norm(h))


def window_index(start, n, stride, offsets):
    """offsets in [0, 1] -> frame indices of T frames for each clip (clips x windows x T).

    A clip too short for the requested stride uses the largest stride that fits
    (one 52-frame clip in the training set).
    """
    step = torch.minimum(torch.full_like(n, stride), (n - 1) // (T - 1))
    room = n - (T - 1) * step - 1
    first = (offsets * room[:, None]).round().long()
    return start[:, None, None] + first[..., None] + torch.arange(T, device=start.device) * step[:, None, None]


def train_probe(x, start, n, y, stride, condition, kind, seed, mu, sd, symmetric):
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    steps_in = 1 if condition == "single" else T
    model = Probe(x.shape[-1], kind, steps_in).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    per_epoch = (len(y) + BATCH - 1) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EPOCHS * per_epoch, pct_start=0.1)
    model.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(len(y), device="cuda", generator=g)
        for b in range(per_epoch):
            ix = perm[b * BATCH:(b + 1) * BATCH]
            off = torch.rand(len(ix), 1, device="cuda", generator=g)
            frames = window_index(start[ix], n[ix], stride, off)[:, 0]
            target = y[ix]
            if symmetric:
                # Play half of the windows backwards; a reversed rotation is the opposite class.
                back = torch.rand(len(ix), device="cuda", generator=g) < 0.5
                frames = torch.where(back[:, None], frames.flip(1), frames)
                target = torch.where(back, FLIP.cuda()[target], target)
            if condition == "shuffled":
                order = torch.rand(frames.shape, device="cuda", generator=g).argsort(1)
                frames = frames.gather(1, order)
            elif condition == "single":
                pick = torch.randint(T, (len(ix), 1), device="cuda", generator=g)
                frames = frames.gather(1, pick)
            loss = F.cross_entropy(model(((x[frames] - mu) / sd).float()), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.inference_mode()
def predict(model, x, start, n, stride, condition, mu, sd, reverse=False, seed=0):
    off = torch.linspace(0, 1, WINDOWS, device="cuda")[None].expand(len(start), -1)
    frames = window_index(start, n, stride, off)  # clips x W x T
    if reverse:
        frames = frames.flip(-1)
    if condition == "shuffled":
        g = torch.Generator(device="cuda").manual_seed(1000 + seed)
        frames = frames.gather(-1, torch.rand(frames.shape, device="cuda", generator=g).argsort(-1))
    elif condition == "single":
        frames = frames[..., T // 2 : T // 2 + 1]
    flat = frames.flatten(0, 1)
    logits = model(((x[flat] - mu) / sd).float()).log_softmax(-1)
    return logits.reshape(len(start), WINDOWS, -1)


def load_features(arm, feature, panel="toy_train"):
    with np.load(FEAT / f"{panel}_{arm}.npz") as f:
        if panel == "toy_train":
            v = f[feature]
            return torch.from_numpy(v.reshape(len(v), -1)).cuda()
        out = {}
        for key in f.files:
            clip, name = key.split("|")
            if name == feature:
                out[clip] = torch.from_numpy(f[key].reshape(len(f[key]), -1)).cuda()
        return out


def main(arm, feature, kind, strides, protocol):
    symmetric = protocol == "sym"
    rows = toy_train_index()
    fold_of = object_folds(rows)
    fold = np.array([fold_of[r["object"]] for r in rows])
    y = torch.tensor([CLASSES.index(r["motion"]) for r in rows]).cuda()
    start = torch.tensor([r["start"] for r in rows]).cuda()
    n = torch.tensor([r["n"] for r in rows]).cuda()
    assert int(n.min()) >= T
    x = load_features(arm, feature)
    held = load_features(arm, feature, "toy_video24")
    held_names = sorted(held)
    hx = torch.cat([held[k] for k in held_names])
    hn = torch.tensor([len(held[k]) for k in held_names]).cuda()
    hstart = torch.cumsum(hn, 0) - hn
    save = dict(clip=np.array([r["clip"] for r in rows]), object=np.array([r["object"] for r in rows]),
                label=y.cpu().numpy(), fold=fold, held_clip=np.array(held_names))
    for stride in strides:
        conditions = ("ordered", "shuffled") + (("single",) if stride == strides[-1] else ())
        for condition in conditions:
            logits = torch.zeros(SEEDS, len(rows), WINDOWS, len(CLASSES), device="cuda")
            rev = torch.zeros_like(logits)
            for f in range(FOLDS):
                tr = torch.from_numpy(np.flatnonzero(fold != f)).cuda()
                te = torch.from_numpy(np.flatnonzero(fold == f)).cuda()
                # Standardisation statistics from the probe-training clips only.
                mask = torch.zeros(len(x), dtype=torch.bool, device="cuda")
                for i in tr.tolist():
                    mask[rows[i]["start"]: rows[i]["start"] + rows[i]["n"]] = True
                mu = x[mask].float().mean(0)
                sd = x[mask].float().std(0).clamp_min(1e-6)
                for seed in range(SEEDS):
                    model = train_probe(x, start[tr], n[tr], y[tr], stride, condition, kind, seed, mu, sd, symmetric)
                    logits[seed, te] = predict(model, x, start[te], n[te], stride, condition, mu, sd, seed=seed)
                    rev[seed, te] = predict(model, x, start[te], n[te], stride, condition, mu, sd, reverse=True, seed=seed)
            save[f"s{stride}|{condition}"] = logits.cpu().numpy().astype("float32")
            save[f"s{stride}|{condition}_reversed"] = rev.cpu().numpy().astype("float32")
            if condition == "ordered":
                # Held-out objects: probes fitted on all 755 clips.
                mu = x.float().mean(0)
                sd = x.float().std(0).clamp_min(1e-6)
                fwd, bwd = [], []
                for seed in range(SEEDS):
                    model = train_probe(x, start, n, y, stride, condition, kind, seed, mu, sd, symmetric)
                    fwd.append(predict(model, hx, hstart, hn, stride, condition, mu, sd))
                    bwd.append(predict(model, hx, hstart, hn, stride, condition, mu, sd, reverse=True))
                save[f"s{stride}|held_forward"] = torch.stack(fwd).cpu().numpy().astype("float32")
                save[f"s{stride}|held_reversed"] = torch.stack(bwd).cpu().numpy().astype("float32")
            acc = (logits.mean(2).argmax(-1) == y).float().mean().item()
            racc = (rev.mean(2).argmax(-1) == FLIP.cuda()[y]).float().mean().item()
            print(arm, feature, kind, protocol, "stride", stride, condition, "acc9 fwd %.4f rev(flipped labels) %.4f" % (acc, racc), flush=True)
    (OUT / "motion").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "motion" / f"{arm}_{feature}_{kind}_{protocol}.npz", **save)


if __name__ == "__main__":
    arm, feature, kind, strides, protocol = sys.argv[1:6]
    assert protocol in ("natural", "sym")
    main(arm, feature, kind, [int(s) for s in strides.split(",")], protocol)
