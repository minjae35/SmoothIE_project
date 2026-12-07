"""Audit of the Toybox cross-clip retrieval score and its re-evaluation.

Part A reproduces the stored toy_map numbers and checks the AP code against scikit-learn.
Part B checks object, clip, file and near-duplicate overlap between the encoder training
set, the development cohort (108 objects) and the independent cohort (73 objects).
Part C measures how much of the task can be solved from recording context alone.
Part D scores the three encoders under the original and the stricter protocols.
"""

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from common import AN, ARMS, FEAT, OUT, ROOT, TOY_DEV, TOY_NEW, V3, read, toy_train_index, write
from smoothie.metrics.retrieval import retrieval_scores_tie_aware

DRAWS = 10000
STORED = {"frozen": "frozen_0", "gc_v3": "geometry_control_5", "vsr_v3": "vsr_5"}


def parse(name):
    cat, oid, _, motion, frame = Path(name).stem.split("_")
    return cat, oid, motion, int(frame)


def cohort_rows(panel):
    """Rows shaped like the development manifest: object, role and the frame names."""
    if panel == "toy_dev":
        rows = []
        for r in read(TOY_DEV / "manifest.json")["rows"]:
            rows.append(
                dict(
                    category=r["category"],
                    id=r["id"],
                    role=r["role"],
                    **{k: [Path(n).name for n in r.get(k, [])] for k in ("rxplus", "ryplus", "series")},
                )
            )
        return rows
    # Independent cohort: frame lists of the pre-score lock of 2026-11-28.
    proto = read(AN / "temporal_toybox_heldout/protocol.json")
    return [
        dict(category=r["category"], id=r["id"], role="query",
             **{k: [Path(n).name for n in r[k]] for k in ("rxplus", "ryplus", "series")})
        for r in proto["objects"]
    ]


def ap_reference(sim, relevant):
    return float(average_precision_score(relevant, sim))


def score_protocol(feats, index, rows, gallery_rows, scope):
    """Per-object mean AP over both directions (ryplus->rxplus and rxplus->ryplus)."""
    out = {}
    for row in rows:
        key = row["category"] + "/" + row["id"]
        maps, recall, reference = [], [], []
        for qk, gk in (("ryplus", "rxplus"), ("rxplus", "ryplus")):
            peers = [r for r in gallery_rows if (scope == "all" or r["category"] == row["category"]) and r.get(gk)]
            q = feats[[index[n] for n in row[qk]]]
            g = feats[[index[n] for r in peers for n in r[gk]]]
            ids = np.array([r["category"] + "/" + r["id"] for r in peers for _ in r[gk]])
            res = retrieval_scores_tie_aware(q, [key] * len(q), g, ids)
            maps.append(res["mAP"])
            recall.append(res["recall_at_1"])
            sim = q @ g.T
            reference.append(np.mean([ap_reference(s, ids == key) for s in sim]))
        out[key] = dict(map=float(np.mean(maps)), r1=float(np.mean(recall)), map_sklearn=float(np.mean(reference)))
    return out


def one_direction(feats, index, rows, gallery_rows, scope, qk="ryplus", gk="rxplus"):
    out = {}
    for row in rows:
        key = row["category"] + "/" + row["id"]
        peers = [r for r in gallery_rows if (scope == "all" or r["category"] == row["category"]) and r.get(gk)]
        q = feats[[index[n] for n in row[qk]]]
        g = feats[[index[n] for r in peers for n in r[gk]]]
        ids = np.array([r["category"] + "/" + r["id"] for r in peers for _ in r[gk]])
        res = retrieval_scores_tie_aware(q, [key] * len(q), g, ids)
        out[key] = dict(map=res["mAP"], r1=res["recall_at_1"])
    return out


def bootstrap(values, cats, rng):
    """Category-stratified object bootstrap of a mean (values: objects x columns)."""
    values = np.asarray(values, dtype="d")
    groups = [np.flatnonzero(cats == c) for c in np.unique(cats)]
    draws = np.empty((DRAWS,) + values.shape[1:])
    for d in range(DRAWS):
        ix = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws[d] = values[ix].mean(0)
    return draws


def summarise(per_arm, keys, metric="map"):
    """Means, paired differences and 95% intervals; object is the resampling unit."""
    cats = np.array([k.split("/")[0] for k in keys])
    table = np.array([[per_arm[a][k][metric] for a in ARMS] for k in keys])
    diffs = np.stack([table[:, 1] - table[:, 0], table[:, 2] - table[:, 0], table[:, 2] - table[:, 1]], 1)
    rng = np.random.default_rng(0)
    b = bootstrap(np.concatenate([table, diffs], 1), cats, rng)
    lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
    names = list(ARMS) + ["gc_v3-frozen", "vsr_v3-frozen", "vsr_v3-gc_v3"]
    means = np.concatenate([table.mean(0), diffs.mean(0)])
    out = {n: dict(mean=float(m), ci95=[float(a), float(c)]) for n, m, a, c in zip(names, means, lo, hi)}
    # Exact-style sign-flip permutation test on the paired object differences.
    for j, n in enumerate(names[3:]):
        d = diffs[:, j]
        flips = rng.choice([-1.0, 1.0], (DRAWS, len(d)))
        out[n]["p_signflip"] = float(((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-15).sum() + 1) / (DRAWS + 1))
        out[n]["objects_improved"] = int((d > 1e-12).sum())
        out[n]["objects_worse"] = int((d < -1e-12).sum())
    out["n_objects"] = len(keys)
    return out


def colour_features(rgb):
    """Non-learned context descriptors: border mean colour and a coarse RGB histogram."""
    n, h, w, _ = rgb.shape
    a, b = h // 4, 3 * h // 4
    mask = np.ones((h, w), bool)
    mask[a:b, a:b] = False
    border = rgb[:, mask].astype("d")
    mean = border.mean(1)
    std = border.std(1)
    q = (rgb[:, mask] // 32).astype(int)
    code = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    hist = np.stack([np.bincount(c, minlength=512) for c in code]).astype("d")
    hist = np.sqrt(hist / hist.sum(1, keepdims=True))
    stat = np.concatenate([mean, std], 1)
    stat = (stat - stat.mean(0)) / stat.std(0)
    return dict(border_colour_stats=stat, border_colour_hist=hist)


def chance_map(n_gallery, n_pos, rng, trials=20000):
    vals = []
    rel = np.zeros(n_gallery, bool)
    rel[:n_pos] = True
    for _ in range(trials):
        r = rel[rng.permutation(n_gallery)]
        hits = np.flatnonzero(r)
        vals.append(np.mean((np.arange(len(hits)) + 1) / (hits + 1)))
    return float(np.mean(vals))


def load(panel, arm):
    with np.load(FEAT / f"{panel}_{arm}.npz") as f:
        return {k: f[k] for k in f.files if k != "tokens"}


def main():
    result = {}
    train = toy_train_index()
    train_objects = {r["object"] for r in train}
    train_clips = {r["clip"] for r in train}
    dev_rows = cohort_rows("toy_dev")
    dev_queries = [r for r in dev_rows if r["role"] == "query"]
    dev_refs = [r for r in dev_rows if r["role"] == "ref"]

    # ---------- Part A: reproduction and AP check ----------
    feats = {a: load("toy_dev", a) for a in ARMS}
    names = feats["frozen"]["names"].tolist()
    index = {n: i for i, n in enumerate(names)}
    keys = [r["category"] + "/" + r["id"] for r in dev_queries]
    orig = {a: score_protocol(feats[a]["pooled"], index, dev_queries, dev_queries, "category") for a in ARMS}
    repro = {}
    for a in ARMS:
        stored = read(V3 / f"{STORED[a]}_metrics.json")["per_unit"]["toy_map"]
        mine = np.array([orig[a][k]["map"] for k in keys])
        ref = np.array([orig[a][k]["map_sklearn"] for k in keys])
        repro[a] = dict(
            stored_mean=float(np.mean([stored[k] for k in keys])),
            recomputed_mean=float(mine.mean()),
            max_abs_object_difference=float(np.max(np.abs(mine - np.array([stored[k] for k in keys])))),
            sklearn_mean=float(ref.mean()),
            max_abs_difference_vs_sklearn=float(np.max(np.abs(mine - ref))),
            recall_at_1=float(np.mean([orig[a][k]["r1"] for k in keys])),
            objects_at_map_1=int((mine > 1 - 1e-12).sum()),
        )
    result["reproduction"] = repro

    # ---------- Part B: overlap ----------
    new_files = sorted(p.name for p in TOY_NEW.glob("*.png"))
    new_objects = {"/".join(parse(n)[:2]) for n in new_files}
    dev_objects = {r["category"] + "/" + r["id"] for r in dev_rows}
    dev_clips = {"_".join(Path(n).stem.split("_")[:4]) for n in names}
    new_clips = {"_".join(Path(n).stem.split("_")[:4]) for n in new_files}

    def digest(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    dev_hash = {n: digest(TOY_DEV / "png" / n) for n in names}
    new_hash = {n: digest(TOY_NEW / n) for n in new_files}
    q_names = {n for r in dev_queries for n in r["ryplus"]}
    g_names = {n for r in dev_queries for n in r["rxplus"]}
    result["overlap"] = dict(
        train_objects=len(train_objects),
        train_clips=len(train_clips),
        train_frames=sum(r["n"] for r in train),
        dev_objects=len(dev_objects),
        dev_query_objects=len(dev_queries),
        dev_reference_objects=len(dev_refs),
        new_objects=len(new_objects),
        objects_train_and_dev=sorted(train_objects & dev_objects),
        objects_train_and_new=sorted(train_objects & new_objects),
        objects_dev_and_new=sorted(dev_objects & new_objects),
        clips_train_and_dev=sorted(train_clips & dev_clips),
        clips_train_and_new=sorted(train_clips & new_clips),
        dev_categories_seen_in_training=sorted({k.split("/")[0] for k in dev_objects} & {k.split("/")[0] for k in train_objects}),
        new_categories_seen_in_training=sorted({k.split("/")[0] for k in new_objects} & {k.split("/")[0] for k in train_objects}),
        duplicate_file_hashes_within_dev=len(dev_hash) - len(set(dev_hash.values())),
        duplicate_file_hashes_within_new=len(new_hash) - len(set(new_hash.values())),
        identical_files_dev_and_new=len(set(dev_hash.values()) & set(new_hash.values())),
        query_and_gallery_shared_files=len(q_names & g_names),
        query_and_gallery_shared_clips=len({"_".join(n.split("_")[:4]) for n in q_names} & {"_".join(n.split("_")[:4]) for n in g_names}),
        query_frame_numbers_example={k: [parse(n)[3] for n in dev_queries[0][k]] for k in ("rxplus", "ryplus", "series")},
    )
    # Minimum frame gap inside each role (source PNGs are 1 fps).
    gaps = [np.diff(sorted(parse(n)[3] for n in r[k])).min() for r in dev_queries for k in ("rxplus", "ryplus")]
    result["overlap"]["min_frame_gap_within_query_or_gallery_set"] = int(min(gaps))

    # Near-duplicate search against the encoder training frames (Frozen pooled features).
    tf = FEAT / "toy_train_frozen.npz"
    if tf.exists():
        import torch

        with np.load(tf) as f:
            bank = torch.from_numpy(f["pooled"]).cuda()
        labels = np.concatenate([[r["object"]] * r["n"] for r in train])
        cats = np.array([o.split("/")[0] for o in labels])
        near = {}
        for panel, fz in (("toy_dev", feats["frozen"]), ("toy_new", load("toy_new", "frozen"))):
            q = torch.from_numpy(fz["pooled"]).cuda()
            sim, arg = (q @ bank.T).max(1)
            sim, arg = sim.cpu().numpy(), arg.cpu().numpy()
            qcat = np.array([parse(n)[0] for n in fz["names"]])
            near[panel] = dict(
                max=float(sim.max()),
                p99=float(np.quantile(sim, 0.99)),
                median=float(np.median(sim)),
                top_matches=[
                    dict(image=str(fz["names"][i]), train_object=str(labels[arg[i]]), cosine=float(sim[i]))
                    for i in np.argsort(-sim)[:5]
                ],
                median_seen_category=float(np.median(sim[np.isin(qcat, np.unique(cats))])) if np.isin(qcat, np.unique(cats)).any() else None,
            )
        # Reference: nearest frame of a different training object vs of the same object's other clips.
        rng = np.random.default_rng(0)
        pick = rng.choice(len(labels), 4000, replace=False)
        clip_of = np.concatenate([[r["clip"]] * r["n"] for r in train])
        s = bank[pick] @ bank.T
        other = torch.from_numpy(labels[None, :] != labels[pick][:, None]).cuda()
        same_other_clip = torch.from_numpy((labels[None, :] == labels[pick][:, None]) & (clip_of[None, :] != clip_of[pick][:, None])).cuda()
        near["reference_training"] = dict(
            nearest_other_object_median=float(s.masked_fill(~other, -1).max(1).values.median()),
            nearest_other_object_p99=float(s.masked_fill(~other, -1).max(1).values.quantile(0.99)),
            nearest_same_object_other_clip_median=float(s.masked_fill(~same_other_clip, -1).max(1).values.median()),
            nearest_same_object_other_clip_p01=float(s.masked_fill(~same_other_clip, -1).max(1).values.quantile(0.01)),
        )
        result["near_duplicates_vs_training_frames"] = near
        del bank, s
    # Query-to-gallery similarity in the development cohort (Frozen): are positives near-duplicates?
    fz = feats["frozen"]["pooled"]
    pos, neg = [], []
    for r in dev_queries:
        q = fz[[index[n] for n in r["ryplus"]]]
        for o in dev_queries:
            if o["category"] != r["category"]:
                continue
            s = (q @ fz[[index[n] for n in o["rxplus"]]].T).ravel()
            (pos if o is r else neg).extend(s)
    rgb = np.load(FEAT / "toy_dev_rgb.npy")
    pix = []
    for r in dev_queries:
        a = rgb[[index[n] for n in r["ryplus"]]].astype("d")
        b = rgb[[index[n] for n in r["rxplus"]]].astype("d")
        pix.append(np.abs(a[:, None] - b[None]).mean((2, 3, 4)).min())
    result["query_gallery_similarity_frozen"] = dict(
        positive_cosine_median=float(np.median(pos)),
        positive_cosine_max=float(np.max(pos)),
        negative_cosine_median=float(np.median(neg)),
        negative_cosine_max=float(np.max(neg)),
        min_mean_abs_pixel_difference_query_vs_own_gallery=float(np.min(pix)),
        median_of_object_min_pixel_difference=float(np.median(pix)),
    )

    # ---------- Part C and D: protocols ----------
    rng = np.random.default_rng(0)
    result["chance_map"] = dict(
        gallery24_pos4=chance_map(24, 4, rng),
        gallery288_pos4=chance_map(288, 4, rng),
    )
    protocols = {}

    def run(tag, per_arm, keys):
        protocols[tag] = dict(
            map=summarise(per_arm, keys, "map"), recall_at_1=summarise(per_arm, keys, "r1")
        )
        protocols[tag]["per_object"] = {a: {k: per_arm[a][k]["map"] for k in keys} for a in ARMS}

    run("dev72/original(within-category,both directions,full frame)", orig, keys)
    seen = {"cat", "duck", "giraffe", "horse"}
    for name, sel in (("seen-category(animals)", [k for k in keys if k.split("/")[0] in seen]),
                      ("unseen-category", [k for k in keys if k.split("/")[0] not in seen])):
        protocols[f"dev72/original/{name}"] = dict(map=summarise(orig, sel, "map"))
    for variant in ("pooled", "cls", "centre_pooled", "border_pooled"):
        for scope in ("category", "all"):
            if variant == "pooled" and scope == "category":
                continue
            per = {a: score_protocol(feats[a][variant], index, dev_queries, dev_queries, scope) for a in ARMS}
            run(f"dev72/{variant}/gallery={scope}", per, keys)
    # Non-learned context descriptors on the development cohort.
    colour = colour_features(rgb)
    protocols["dev72/context-only descriptors (no encoder)"] = {
        k: {
            scope: float(np.mean([v["map"] for v in score_protocol(
                v_ / np.linalg.norm(v_, axis=1, keepdims=True), index, dev_queries, dev_queries, scope).values()]))
            for scope in ("category", "all")
        }
        for k, v_ in colour.items()
    }

    # Independent cohort (73 objects, eight categories absent from encoder training).
    nf = {a: load("toy_new", a) for a in ARMS}
    nindex = {n: i for i, n in enumerate(nf["frozen"]["names"].tolist())}
    new_rows = cohort_rows("toy_new")
    nkeys = [r["category"] + "/" + r["id"] for r in new_rows]
    assert len(nkeys) == 73 and not set(nkeys) & (dev_objects | train_objects)
    for variant in ("pooled", "cls", "centre_pooled", "border_pooled"):
        for scope in ("category", "all"):
            per = {a: score_protocol(nf[a][variant], nindex, new_rows, new_rows, scope) for a in ARMS}
            run(f"new73/{variant}/gallery={scope}", per, nkeys)
    per = {a: one_direction(nf[a]["pooled"], nindex, new_rows, new_rows, "category") for a in ARMS}
    run("new73/pooled/gallery=category/ryplus->rxplus only (2026-11-28 lock)", per, nkeys)
    nrgb = np.load(FEAT / "toy_new_rgb.npy")
    protocols["new73/context-only descriptors (no encoder)"] = {
        k: {
            scope: float(np.mean([v["map"] for v in score_protocol(
                v_ / np.linalg.norm(v_, axis=1, keepdims=True), nindex, new_rows, new_rows, scope).values()]))
            for scope in ("category", "all")
        }
        for k, v_ in colour_features(nrgb).items()
    }
    # Largest gallery available on disk: every object of both cohorts (181 objects, 12 categories).
    joint = {}
    for a in ARMS:
        for variant in ("pooled", "centre_pooled", "border_pooled"):
            fz = np.concatenate([feats[a][variant], nf[a][variant]])
            jindex = {**index, **{n: i + len(index) for n, i in nindex.items()}}
            gallery = dev_rows + new_rows
            joint.setdefault(variant, {})[a] = one_direction(fz, jindex, dev_queries + new_rows, gallery, "all")
    for variant, per in joint.items():
        run(f"joint181-gallery/{variant}/queries=new73 (ryplus->rxplus)", per, nkeys)
        run(f"joint181-gallery/{variant}/queries=dev72 (ryplus->rxplus)", per, keys)
    result["chance_map"]["gallery724_pos4"] = chance_map(724, 4, rng)
    result["protocols"] = protocols
    return result


if __name__ == "__main__":
    result = main()
    write(OUT / "retrieval_audit.json", result)
    import json

    print(json.dumps({k: v for k, v in result.items() if k != "protocols"}, indent=1))
    for k, p in result["protocols"].items():
        if "map" in p:
            m = p["map"]
            print(k, "|", " ".join(f"{m[a]['mean']:.4f}" for a in ARMS), "| gc-fz %.4f [%.4f, %.4f] p=%.4f" % (
                m["gc_v3-frozen"]["mean"], *m["gc_v3-frozen"]["ci95"], m["gc_v3-frozen"]["p_signflip"]),
                "| vsr-gc %.4f [%.4f, %.4f]" % (m["vsr_v3-gc_v3"]["mean"], *m["vsr_v3-gc_v3"]["ci95"]))
        else:
            print(k, p)
