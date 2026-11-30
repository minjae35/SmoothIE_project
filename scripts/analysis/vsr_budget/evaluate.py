"""Use the established, opened RGB panels and their original scorers for phase one."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vsr_runtime import AN, DEV, OUT, ROOT, fresh, read, torch_setup, write
import sys

sys.path.insert(0, str(ROOT / "scripts/analysis/temporal_toybox"))
import replicate_eval as old
from cache_anchor_motion import local_distances
from smoothie.metrics.collapse import collapse_stats
from smoothie.metrics.trajectory import window_scores, log_speed_jerk
from smoothie.models.smoothie import normalize_uint8

CACHE = Path("/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache")
LOCK = AN / "selective_seed0/dev_lock.json"
FROZEN = AN / "temporal_toybox/frozen_pooled.npy"


@torch.inference_mode()
def encode(model, rgb, mask=None):
    data = normalize_uint8(torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2), "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        bb = model.backbone
        x = bb.prepare_tokens_with_masks(data)
        for block in bb.blocks:
            x = block(x)
        tokens = F.normalize(bb.norm(x)[:, 1:].float(), dim=-1)
    if mask is not None:
        tokens = tokens * torch.from_numpy(mask).cuda().flatten(1)[:, :, None]
    return F.normalize(tokens.sum(1), dim=-1).cpu().numpy()


def image_bank(model, path):
    rgb = np.load(CACHE / "real_rgb.npy", mmap_mode="r")
    mask = np.load(CACHE / "real_valid.npy", mmap_mode="r")
    assert len(rgb) == len(mask) == 86701 and not path.exists()
    partial = path.with_suffix(".partial.npy")
    if partial.exists():
        raise FileExistsError(partial)
    bank = np.lib.format.open_memmap(partial, mode="w+", dtype="f", shape=(len(rgb), 768))
    for s in range(0, len(rgb), 32):
        bank[s : s + 32] = encode(model, rgb[s : s + 32].copy(), mask[s : s + 32].copy())
    bank.flush()
    del bank
    partial.rename(path)


def toy_bank(model):
    rows = [r for r in read(DEV / "manifest.json")["rows"] if r["role"] == "query"]
    names = sorted({n for r in rows for role in ("rxplus", "ryplus", "series") for n in r[role]})
    feats = []
    for i in range(0, len(names), 32):
        images = []
        for name in names[i : i + 32]:
            with Image.open(DEV / "png" / Path(name).name) as im:
                images.append(
                    np.array(im.convert("RGB").resize((336, 336), Image.Resampling.BILINEAR))
                )
        feats.append(encode(model, np.stack(images)))
    return names, np.concatenate(feats), rows


def toy_scores(names, values, rows, frozen):
    index = {k: i for i, k in enumerate(names)}
    scores = defaultdict(dict)
    for row in rows:
        key = row["category"] + "/" + row["id"]
        peers = [r for r in rows if r["category"] == row["category"]]
        maps, margins, acc = [], [], []
        for qk, gk in [("ryplus", "rxplus"), ("rxplus", "ryplus")]:
            q = values[[index[n] for n in row[qk]]]
            g = values[[index[n] for r in peers for n in r[gk]]]
            ids = np.array([r["id"] for r in peers for _ in r[gk]])
            res = old.retrieval_scores_tie_aware(q, [row["id"]] * len(q), g, ids)
            maps.append(res["mAP"])
            acc.append(res["recall_at_1"])
            sim = q @ g.T
            margins.extend(sim[:, ids == row["id"]].max(1) - sim[:, ids != row["id"]].max(1))
        ix = [index[n] for n in row["series"]]
        z = values[ix]
        dist = 1 - (z[:-1] * z[1:]).sum(1)
        es, js = [], []
        missing = 0
        for j in range(len(z) - 4):
            base = window_scores(frozen[ix][j : j + 5])
            if base is None or log_speed_jerk(frozen[ix][j : j + 5]) is None:
                continue
            cand = window_scores(z[j : j + 5])
            jerk = log_speed_jerk(z[j : j + 5])
            if cand is None or jerk is None:
                missing += 1
                continue
            es.append(max(0.0, cand["alpha_h"] - base["alpha_coarse"] / 2))
            js.append(jerk)
        for m, v in dict(
            toy_map=np.mean(maps),
            toy_margin=np.mean(margins),
            toy_acc=np.mean(acc),
            toy_D=dist.mean(),
            toy_P95=np.quantile(dist, 0.95),
            toy_E=np.mean(es),
            toy_J=np.mean(js),
            toy_missing=missing,
        ).items():
            scores[m][key] = float(v)
    return scores


def score_real(bank, ref, lock):
    rows = lock["pose_rows"]
    ids = lock["pose_indices"]
    z = bank[ids].astype("d")
    base = ref[ids].astype("d")
    index = {r["spin_id"]: i for i, r in enumerate(rows)}
    table = {(r["spin_id"], j): z[i, j] for i, r in enumerate(rows) for j in range(72)}
    d = old.dev_eval
    pairs = d.load_pair_table(set(index))
    dist = local_distances(table, rows, pairs, d.LOW, d.HIGH)
    out = {
        k: {key: float(r[col]) for key, r in dist.items() if r[col] is not None}
        for k, col in [("D", "d5"), ("P95", "p95"), ("D90", "d90")]
    }
    wins = d.collect_windows(rows, pairs, d.LOW, d.HIGH)
    assert len(wins) == 1199
    groups = defaultdict(list)
    missing = 0
    for w in wins:
        i = index[w["spin_id"]]
        slots = w["slots"][:5]
        f = window_scores(base[i, slots])
        if f is None or log_speed_jerk(base[i, slots]) is None:
            continue
        c = window_scores(z[i, slots])
        j = log_speed_jerk(z[i, slots])
        if c is None or j is None:
            missing += 1
            continue
        groups[w["family"]].append(
            [max(0.0, c["alpha_h"] - 0.5 * f["alpha_coarse"]), j, c["alpha_coarse"]]
        )
    for i, k in enumerate(["E", "J", "coarse"]):
        out[k] = {fam: float(np.mean(np.array(v)[:, i])) for fam, v in groups.items()}
    out["pose"] = {r["family"]: float(x) for r, x in zip(rows, old.pose(rows, z), strict=True)}
    # Cross-session object identity and retrieval use precisely the same locked galleries.
    core = old.retrieval_by_object(
        dict(zip((r["frame"] for r in lock["core"]), bank[len(lock["abo"]) :], strict=True)),
        lock["core"],
    )
    for k, col in [("map", "mAP"), ("object", "recall_at_1")]:
        out[k] = {str(key): float(r[col]) for key, r in core.items()}
    labels = np.array([r["product_type"] for r in lock["cat"]])
    means = old.unit(np.stack([bank[ix].astype("d").mean(0) for ix in lock["fit_indices"]]))
    flags = old.family_flags(
        labels, np.array(lock["fit_labels"]), means, bank[lock["cat_indices"]].astype("d")
    )
    out["category"] = {
        r["family"]: int(v) for r, v in zip(lock["cat"], flags["category"], strict=True)
    }
    structure = collapse_stats(z.reshape(-1, 768))
    return out, dict(
        rank=structure["normalized_effective_rank"],
        variance=structure["mean_variance"],
        missing=missing,
        windows=len(wins),
        scored=sum(map(len, groups.values())),
    )


def evaluate(arm, epoch):
    torch_setup()
    model, _ = fresh()
    lock = read(LOCK)
    ref = np.load(FROZEN, mmap_mode="r")
    if arm == "frozen":
        path = FROZEN
        rgb = np.load(CACHE / "real_rgb.npy", mmap_mode="r")
        mask = np.load(CACHE / "real_valid.npy", mmap_mode="r")
        ix = np.linspace(0, len(ref) - 1, 64, dtype=int)
        checked = np.concatenate([encode(model, rgb[sl], mask[sl]) for sl in np.array_split(ix, 2)])
        dots = (checked * ref[ix]).sum(1)
        assert dots.min() > 0.99995, float(dots.min())
    else:
        n = read(OUT / "train_manifest.json")["steps"]
        ck = torch.load(
            OUT / arm / "seed_0" / f"step_{epoch * n:06}.pt", map_location="cpu", weights_only=False
        )
        assert ck["step"] == epoch * n and ck["arm"] == arm
        model.load_lora_state(ck["model"])
        path = OUT / f"{arm}_{epoch}_features.npy"
        image_bank(model, path)
    names, values, rows = toy_bank(model)
    if arm == "frozen":
        with (OUT / "toy_frozen.npz").open("xb") as f:
            np.savez(f, names=names, values=values)
        toyref = values
    else:
        with np.load(OUT / "toy_frozen.npz") as f:
            assert f["names"].tolist() == names
            toyref = f["values"]
    scored, stats = score_real(np.load(path, mmap_mode="r"), ref, lock)
    scored.update(toy_scores(names, values, rows, toyref))
    if arm == "frozen":
        stored = read(AN / "temporal_toybox/evaluation.json")["development"]["frozen"]
        for k, oldkey in [("D", "d5"), ("map", "core_map"), ("J", "jerk")]:
            assert abs(np.mean(list(scored[k].values())) - stored[oldkey]) < 1e-6
        cat = defaultdict(list)
        for r in lock["cat"]:
            cat[r["product_type"]].append(scored["category"][r["family"]])
        assert abs(np.mean([np.mean(a) for a in cat.values()]) - stored["macro_category"]) < 1e-6
        oldtoy = read(AN / "toybox_epoch1/N/dev_00000.json")["mean"]
        for k, oldkey in [("toy_map", "map"), ("toy_D", "distance"), ("toy_J", "jerk")]:
            assert abs(np.mean(list(scored[k].values())) - oldtoy[oldkey]) < 0.001
        stats["feature_min_cosine"] = float(dots.min())
    write(OUT / f"{arm}_{epoch}_metrics.json", dict(per_unit=scored, structure=stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["frozen", "vsr", "geometry_control"])
    p.add_argument("epoch", type=int)
    args = p.parse_args()
    evaluate(args.arm, args.epoch)
