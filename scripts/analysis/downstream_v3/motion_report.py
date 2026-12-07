"""Scores and object-level statistics for the Toybox motion probes."""

import sys

import numpy as np

from common import ARMS, OUT, write

DRAWS = 10000
FLIP = np.array([1, 0, 3, 2, 5, 4, 6, 7, 8])
CONTRASTS = ((1, 0), (2, 0), (2, 1))


def clip_scores(logits, y):
    """logits: seeds x clips x windows x 9 -> clips x 3 (nine-way, axis, direction); seed mean."""
    l = logits.mean(2)
    nine = (l.argmax(-1) == y).mean(0)
    axis_logit = np.stack(
        [np.logaddexp(l[..., 0], l[..., 1]), np.logaddexp(l[..., 2], l[..., 3]),
         np.logaddexp(l[..., 4], l[..., 5]), l[..., 6], l[..., 7], l[..., 8]], -1)
    axis_true = np.where(y < 6, y // 2, y - 3)
    axis = (axis_logit.argmax(-1) == axis_true).mean(0)
    pair = np.minimum((y // 2) * 2, 4)
    idx = np.arange(len(y))
    plus = l[:, idx, pair + 1] > l[:, idx, pair]
    direction = (plus == (y % 2 == 1)).mean(0)
    direction[y >= 6] = np.nan
    return np.stack([nine, axis, direction], 1)


def object_means(values, objects):
    names = np.unique(objects)
    return names, np.stack([np.nanmean(values[objects == o], 0) for o in names])


def bootstrap(table, cats, rng):
    """table: objects x arms x metrics. Category-stratified object bootstrap."""
    groups = [np.flatnonzero(cats == c) for c in np.unique(cats)]
    draws = np.empty((DRAWS,) + table.shape[1:])
    for d in range(DRAWS):
        ix = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws[d] = table[ix].mean(0)
    return draws


def describe(table, cats, rng, names):
    draws = bootstrap(table, cats, rng)
    out = {}
    for m, name in enumerate(names):
        res = {}
        for j, a in enumerate(ARMS):
            res[a] = dict(mean=float(table[:, j, m].mean()),
                          ci95=np.quantile(draws[:, j, m], [0.025, 0.975]).tolist())
        for a, b in CONTRASTS:
            d = draws[:, a, m] - draws[:, b, m]
            p = min(1.0, 2 * max(min((d <= 0).mean(), (d >= 0).mean()), 1 / DRAWS))
            res[f"{ARMS[a]}-{ARMS[b]}"] = dict(mean=float((table[:, a, m] - table[:, b, m]).mean()),
                                               ci95=np.quantile(d, [0.025, 0.975]).tolist(), p_boot=float(p))
        out[name] = res
    return out


def main(feature, kind, protocol):
    files = {a: np.load(OUT / "motion" / f"{a}_{feature}_{kind}_{protocol}.npz") for a in ARMS}
    y = files["frozen"]["label"]
    objects = files["frozen"]["object"]
    held_clips = files["frozen"]["held_clip"]
    keys = sorted(k for k in files["frozen"].files if "|" in k and "held" not in k and not k.endswith("_reversed"))
    rng = np.random.default_rng(0)
    result = dict(feature=feature, probe=kind, protocol=protocol, clips=int(len(y)),
                  objects=int(len(np.unique(objects))), rotation_clips=int((y < 6).sum()), cells={})
    tables = {}
    for key in keys:
        per_arm = []
        for a in ARMS:
            s = clip_scores(files[a][key], y)
            if protocol == "sym":
                s = 0.5 * (s + clip_scores(files[a][key + "_reversed"], FLIP[y]))
            names, m = object_means(s, objects)
            per_arm.append(m)
        table = np.stack(per_arm, 1)
        cats = np.array([n.split("/")[0] for n in names])
        tables[key] = table
        result["cells"][key] = describe(table, cats, rng, ["nine_way", "axis", "direction"])
    # Average over the sampling intervals (no single interval was fixed in advance).
    for condition in ("ordered", "shuffled"):
        sel = [k for k in keys if k.endswith("|" + condition)]
        tables[f"mean|{condition}"] = np.mean([tables[k] for k in sel], 0)
        result["cells"][f"mean|{condition}"] = describe(
            tables[f"mean|{condition}"], cats, rng, ["nine_way", "axis", "direction"])
    keys = keys + ["mean|ordered", "mean|shuffled"]
    # Temporal gain: ordered minus shuffled, with the between-encoder difference.
    for key in keys:
        if key.endswith("|ordered"):
            sh = key.replace("ordered", "shuffled")
            if sh in tables:
                result["cells"][key.replace("ordered", "ordered-minus-shuffled")] = describe(
                    tables[key] - tables[sh], cats, rng, ["nine_way", "axis", "direction"])
    # Per-axis direction accuracy of the ordered probe.
    for key in keys:
        if not key.endswith("|ordered") or key.startswith("mean"):
            continue
        per_axis = {}
        for ax, name in enumerate(("rx", "ry", "rz")):
            sel = (y // 2 == ax) & (y < 6)
            per_arm = []
            for a in ARMS:
                s = clip_scores(files[a][key], y)
                if protocol == "sym":
                    s = 0.5 * (s + clip_scores(files[a][key + "_reversed"], FLIP[y]))
                per_arm.append(object_means(s[sel, 2:3], objects[sel])[1])
            per_axis[name] = describe(np.stack(per_arm, 1), cats, rng, ["direction"])["direction"]
        result["cells"][key + "/direction_by_axis"] = per_axis
    # Held-out objects (ryplus clips of 24 animals no encoder was trained on).
    hcats = np.array([c.split("_")[0] for c in held_clips])
    for key in sorted(k for k in files["frozen"].files if k.endswith("held_forward")):
        per_arm = []
        for a in ARMS:
            f = files[a][key].mean(2)
            r = files[a][key.replace("forward", "reversed")].mean(2)
            fwd = (f[..., 3] > f[..., 2]).mean(0)
            rev = (r[..., 2] > r[..., 3]).mean(0)
            nine = (f.argmax(-1) == 3).mean(0)
            per_arm.append(np.stack([0.5 * (fwd + rev), fwd, rev, nine], 1))
        result["cells"][key.replace("held_forward", "held24")] = describe(
            np.stack(per_arm, 1), hcats, rng,
            ["direction_balanced", "forward_as_ryplus", "reversed_as_ryminus", "nine_way_forward"])
    write(OUT / f"motion_{feature}_{kind}_{protocol}.json", result)
    for key, cell in result["cells"].items():
        for metric, res in cell.items():
            if "frozen" not in res:
                continue
            print(f"{key:34s} {metric:20s}", " ".join(f"{res[a]['mean']:.4f}" for a in ARMS),
                  "| gc-fz %+.4f [%+.4f,%+.4f]" % (res["gc_v3-frozen"]["mean"], *res["gc_v3-frozen"]["ci95"]),
                  "| vsr-gc %+.4f [%+.4f,%+.4f]" % (res["vsr_v3-gc_v3"]["mean"], *res["vsr_v3-gc_v3"]["ci95"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
