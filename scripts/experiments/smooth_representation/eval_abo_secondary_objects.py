"""Evaluate the locked secondary development cohort; no fitting or model selection."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from cache_smooth_representation_dev import AN, DATA, DEST, ROOT, read, sha256
from cache_anchor_motion import PROPOSED_SHA
from eval_instance_aware_retrieval import load_student
from eval_smooth_representation_main import dump, family_flags, unit
from pilot_whole_partial import fixed_crop
from smooth_representation_pilot import Residual
from summarize_smooth_representation import macro, spread
from train_instance_aware import FourBlockStudent, encode_chunks, normalize_uint8

OUT = DEST.parent / "abo_secondary_objects"
ARMS = ("frozen", "proposed", "cls_base", "patch_base")


@torch.inference_mode()
def encode(rows, cfg):
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    backbone = FourBlockStudent().to(device).eval().backbone
    weights = AN / "smooth_distill/proposed.pt"
    assert sha256(weights) == PROPOSED_SHA
    proposed = load_student(weights, device, False)
    heads = {}
    saved = read(DEST / "completion.json")["model_files"]
    for arm in ARMS[2:]:
        path = f"{arm}/model_028.pt"
        assert sha256(DEST / path) == saved[path]
        model = Residual(cfg).to(device).eval()
        model.load_state_dict(torch.load(DEST / path, weights_only=True))
        heads[arm] = model
    images = []
    for row in rows:
        spin = row["spin"]
        for az, digest in zip(row["views"], row["sha"], strict=True):
            path = Path("/workspace/datasets/ABO/eligible/val") / spin[:2] / spin / f"{spin}_{az:02}.jpg"
            assert sha256(path) == digest
            images.append(np.asarray(fixed_crop(path, row["square"])[0], dtype=np.uint8))
    banks = {key: [] for key in ARMS}
    for start in range(0, len(images), 64):
        batch = np.stack(images[start:start + 64])
        x = normalize_uint8(torch.from_numpy(batch).permute(0, 3, 1, 2), device)
        out = backbone.forward_features(x)
        patches = out["x_norm_patchtokens"].reshape(-1, 2, 8, 2, 8, 768).mean((2, 4)).reshape(-1, 4, 768)
        tokens = F.normalize(torch.cat([out["x_norm_clstoken"][:, None], patches], 1).float(), dim=-1)
        tokens = F.normalize(tokens.half().float(), dim=-1)
        banks["frozen"].append(tokens[:, 0].cpu().numpy())
        banks["proposed"].append(encode_chunks(proposed, batch, device, False).float().cpu().numpy())
        for arm, model in heads.items():
            banks[arm].append(model(tokens, cfg["arms"][arm]["input"]).cpu().numpy())
    return {arm: np.concatenate(z).reshape(len(rows), 4, 768).astype(np.float64) for arm, z in banks.items()}


def identity(z, labels):
    correct = np.zeros(len(z))
    margin = np.zeros(len(z))
    rivals = (labels[:, None] == labels) & ~np.eye(len(z), dtype=bool)
    for view in range(4):
        for other in range(4):
            if view == other:
                continue
            sims = z[:, view] @ z[:, other].T
            delta = sims.diagonal() - np.where(rivals, sims, -np.inf).max(1)
            correct += (delta > 0) + 0.5 * (delta == 0)
            margin += delta
    return {"identity_top1": correct / 12, "identity_margin": margin / 12}


def summarize(values, labels, arm, metric):
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    score = values[arm]
    result = dict(macro=float(macro(score, groups)[0]), micro=float(score.mean()), comparisons={})
    for base in ARMS:
        if base == arm:
            continue
        diff = score - values[base]
        point, draws = macro(diff, groups)
        row = spread(point, draws)
        row.pop("p")
        row.pop("margin")
        row.update(worse=int((diff < 0).sum()), better=int((diff > 0).sum()), same=int((diff == 0).sum()))
        row["by_category"] = {str(labels[g[0]]): dict(n=len(g), worse=int((diff[g] < 0).sum()),
                                  better=int((diff[g] > 0).sum()), delta=float(diff[g].mean())) for g in groups}
        effects = [diff[g].mean() for g in groups]
        row["leave_one_category_range"] = [float(f(effects)) for f in (
            lambda v: (sum(v)-max(v))/(len(v)-1), lambda v: (sum(v)-min(v))/(len(v)-1))]
        if metric in ("category", "nearest"):
            row["noninferiority"] = "supported" if row["lower"] > -.01 else "loss" if row["upper"] < -.01 else "unconfirmed"
        result["comparisons"][base] = row
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = DEST / "abo_secondary_views.json"
    rows = read(manifest)["rows"]
    labels = np.array([r["category"] for r in rows])
    ids = {r["family"] for r in rows}
    assert len(rows) == len(ids) == len({r['spin'] for r in rows}) == 111 and len(set(labels)) == 16
    assert all(len(set(r["views"])) == len(r["sha"]) == 4 for r in rows)
    assert read(DEST / "endpoint.json")["common"] == 28
    decisions = read(DEST / "training_cohort.json")
    assert sha256(DATA / "manifest.json") == decisions["manifest"]
    fit = read(DATA / "manifest.json")["rows"]
    assert ids.isdisjoint(r["family"] for r in fit)
    assert {s for r in rows for s in r["sha"]}.isdisjoint(r["sha"] for r in fit)
    components = read(DEST / "abo_secondary_dev_reserve.json")["units"]
    assert len({r["component"] for r in components if r["representative"]["family"] in ids}) == 111
    with np.load(AN / "abo2000_multiview_diagnosis/features.npz") as bank:
        ref_labels = bank["fit_labels"]
        assert len(ref_labels) == 1093 and ids.isdisjoint(bank["fit_ids"])
    assert set(labels) <= set(ref_labels)
    cfg = yaml.safe_load((DATA / "config.lock.yaml").read_text())
    banks = encode(rows, cfg)
    counts = Counter(labels)
    keep = np.array([counts[c] > 1 for c in labels])
    units = []
    measures = {}
    for arm, z in banks.items():
        with np.load(DEST / "evaluation" / (arm + "_reference.npz")) as reference:
            means = reference["means"]
        assert means.shape == (1093, 768)
        flags = family_flags(labels, ref_labels, means, z)
        inst = identity(unit(z[keep]), labels[keep])
        for k, v in {**flags, **inst}.items():
            measures.setdefault(k, {})[arm] = v
        j = 0
        for i, row in enumerate(rows):
            record = dict(model=arm, family=row["family"], spin=row["spin"], category_label=row["category"],
                          category=int(flags["category"][i]), nearest=int(flags["nearest"][i]))
            if keep[i]:
                record.update({k: float(v[j]) for k, v in inst.items()})
                j += 1
            units.append(record)
    with (OUT / "families.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(units[0]) if "identity_margin" in units[0] else [*units[0], "identity_top1", "identity_margin"])
        writer.writeheader()
        writer.writerows(units)
    result = {k: {arm: summarize(values, labels[keep] if k.startswith("identity") else labels, arm, k)
                  for arm in ARMS} for k, values in measures.items()}
    result["provenance"] = dict(families=len(rows), identity_families=int(keep.sum()), counts=counts,
                                view_lock_sha=sha256(manifest), protocol_sha=sha256(ROOT / "docs/plans/abo_secondary_object_readout.md"),
                                source_sha=sha256(Path(__file__)), gallery_files={a: sha256(DEST / 'evaluation' / (a+'_reference.npz')) for a in ARMS})
    dump(OUT / "results.json", result)


if __name__ == "__main__":
    main()
