"""Exploratory comparison of absolute and relative distance changes.

Does not edit the locked protocol or the failure call in results.json.
NAVI numbers come from the saved point cache. YCB per-seed rows are read
again from the same locked pairs because only the three-seed means were stored.
"""

from __future__ import annotations

import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/workspace/SmoothIE_project")
sys.path[:0] = [str(ROOT / "scripts/analysis/ycb_bop")]
import score  # noqa: E402

OUT = ROOT / "outputs/smoothie_analysis/ycb_bop_confirm"
NAVI = ROOT / "outputs/smoothie_analysis/selective_half/navi"
DRAWS = 10000


def bootstrap(values, rng):
    values = np.asarray(values, dtype=np.float64)
    picked = values[rng.integers(0, len(values), size=(DRAWS, len(values)))]
    return {
        "n": int(len(values)),
        "point": float(values.mean()),
        "ci95": [float(np.quantile(picked.mean(1), 0.025)), float(np.quantile(picked.mean(1), 0.975))],
        "n_positive": int(np.sum(values > 0)),
        "n_negative": int(np.sum(values < 0)),
    }


def navi_tables():
    directions = json.loads((NAVI / "local_0" / "directions.json").read_text())
    order = list(json.loads((NAVI / "local_0" / "metrics.json").read_text())["object_values"]["aligned"])
    caches = {}
    for arm in ("control", "local", "global"):
        for seed in range(3):
            data = np.load(NAVI / f"{arm}_{seed}" / "points.npz")
            caches[f"{arm}_{seed}"] = data["values"]
    offsets = np.load(NAVI / "control_0" / "points.npz")["offsets"]
    groups = defaultdict(list)
    for row, start, stop in zip(directions, offsets[:-1], offsets[1:]):
        groups[row["object"]].append((int(start), int(stop)))
    tables = {}
    flips = {}
    for seed in range(3):
        control = caches[f"control_{seed}"]
        local = caches[f"local_{seed}"]
        global_values = caches[f"global_{seed}"]
        changed = local[:, 1] != control[:, 1]
        flips[str(seed)] = {
            "points": int(len(control)),
            "fixed": int(np.sum((local[:, 1] == 1) & (control[:, 1] == 0))),
            "broken": int(np.sum((local[:, 1] == 0) & (control[:, 1] == 1))),
            "changed": int(changed.sum()),
        }
        per = {}
        for arm, values in (("control", control), ("local", local), ("global", global_values)):
            rows = []
            for obj in order:
                parts = [values[start:stop] for start, stop in groups[obj]]
                block = np.concatenate(parts)
                rank_excess = np.where(block[:, 4] > 0, 1 / block[:, 4] - 1, np.nan)
                rows.append({
                    "object": obj,
                    "same": float(block[:, 0].mean()),
                    "pck": float(block[:, 1].mean()),
                    "margin": float(np.nanmean(block[:, 3])),
                    "reciprocal_rank": float(block[:, 4].mean()),
                    "patches_above_true": float(np.nanmean(rank_excess)),
                    "true_ahead": float(np.nanmean(block[:, 3] > 0)),
                    "n": int(len(block)),
                })
            per[arm] = rows
        tables[str(seed)] = per
    return order, tables, flips


def ycb_per_seed():
    eligibility = json.loads((OUT / "eligibility.json").read_text())
    views = {}
    jobs = []
    with zipfile.ZipFile(score.ZIP) as archive:
        for obj_text, pairs in eligibility["pairs"].items():
            if len(pairs) < 8:
                continue
            obj_id = int(obj_text)
            for pair in pairs:
                scene = pair["scene"]
                poses = json.loads((score.ANN / f"{scene:06d}" / "scene_gt.json").read_text())
                infos = json.loads((score.ANN / f"{scene:06d}" / "scene_gt_info.json").read_text())
                cameras = json.loads((score.ANN / f"{scene:06d}" / "scene_camera.json").read_text())
                ends = {}
                for image_id in (pair["a"], pair["b"]):
                    key = (scene, image_id, obj_id)
                    if key not in views:
                        pose = next(row for row in poses[str(image_id)] if int(row["obj_id"]) == obj_id)
                        info = infos[str(image_id)][poses[str(image_id)].index(pose)]
                        views[key] = score.crop_pair(archive, scene, image_id, pose, cameras[str(image_id)], info)
                    ends[image_id] = views[key][1]
                forward = score.matched(ends[pair["a"]], ends[pair["b"]])
                backward = score.matched(ends[pair["b"]], ends[pair["a"]])
                jobs.append((obj_id, (scene, pair["a"], obj_id), (scene, pair["b"], obj_id), forward, backward))
    keys = list(views)
    images = torch.from_numpy(np.stack([views[key][0] for key in keys]))
    gallery = {key: score.foreground(views[key][1]) for key in keys}
    index = {key: i for i, key in enumerate(keys)}
    names = [f"{arm}_{seed}" for seed in (0, 1, 2) for arm in ("control", "local", "global")]
    tails = score.Tails(names)
    banks = {name: [] for name in names}
    for start in range(0, len(keys), 16):
        batch = images[start:start + 16].cuda()
        for name, patches in tails.features(batch):
            banks[name].append(patches.cpu())
    del tails
    torch.cuda.empty_cache()
    features = {name: torch.cat(parts, 0).cuda() for name, parts in banks.items()}
    records = {name: [] for name in names}
    flips = {str(seed): {"fixed": 0, "broken": 0, "points": 0} for seed in range(3)}
    for obj_id, left, right, forward, backward in jobs:
        for source_key, target_key, uvs in ((left, right, forward), (right, left, backward)):
            gallery_index = torch.from_numpy(gallery[target_key]).cuda()
            centers = torch.stack((gallery_index % 24, torch.div(gallery_index, 24, rounding_mode="floor")), dim=1).float() * 14 + 7
            target_uv = torch.from_numpy(uvs[1]).cuda()
            error = torch.cdist(target_uv, centers)
            correct = error <= 14
            for seed in range(3):
                control = point_row(features[f"control_{seed}"], index[source_key], index[target_key], uvs, gallery_index, correct)
                local = point_row(features[f"local_{seed}"], index[source_key], index[target_key], uvs, gallery_index, correct)
                global_row = point_row(features[f"global_{seed}"], index[source_key], index[target_key], uvs, gallery_index, correct)
                for name, row in ((f"control_{seed}", control), (f"local_{seed}", local), (f"global_{seed}", global_row)):
                    row["object"] = obj_id
                    records[name].append(row)
                flips[str(seed)]["points"] += int(local["n"])
                flips[str(seed)]["fixed"] += int(np.sum((local["hit"]) & ~control["hit"]))
                flips[str(seed)]["broken"] += int(np.sum(~local["hit"] & control["hit"]))
    tables = {}
    for seed in range(3):
        tables[str(seed)] = {}
        for arm in ("control", "local", "global"):
            grouped = defaultdict(list)
            for row in records[f"{arm}_{seed}"]:
                grouped[row["object"]].append(row)
            tables[str(seed)][arm] = []
            for obj in sorted(grouped):
                rows = grouped[obj]
                weight = np.array([row["n"] for row in rows])
                def average(key):
                    return float(np.average([row[key] for row in rows], weights=weight))
                tables[str(seed)][arm].append({
                    "object": obj,
                    "same": average("same"),
                    "different": average("different"),
                    "pck": average("pck"),
                    "margin": average("margin"),
                    "reciprocal_rank": average("reciprocal_rank"),
                    "patches_above_true": average("patches_above_true"),
                    "true_ahead": average("true_ahead"),
                    "n": int(weight.sum()),
                })
    return tables, flips


def point_row(bank, source_index, target_index, uvs, gallery_index, correct):
    source = score.sample(bank[source_index:source_index + 1], torch.zeros(len(uvs[0]), dtype=torch.long, device="cuda"), torch.from_numpy(uvs[0]).cuda())
    target = score.sample(bank[target_index:target_index + 1], torch.zeros(len(uvs[1]), dtype=torch.long, device="cuda"), torch.from_numpy(uvs[1]).cuda())
    same = (source - target).square().sum(1)
    cosine = source @ target.T
    different = (2 - 2 * cosine).masked_fill(torch.eye(len(source), device="cuda", dtype=torch.bool), torch.nan)
    gallery = torch.nn.functional.normalize(bank[target_index, gallery_index], dim=-1)
    similarity = source @ gallery.T
    best = similarity.argmax(1)
    hit = correct.gather(1, best[:, None])[:, 0]
    positive = similarity.masked_fill(~correct, -torch.inf).amax(1)
    negative = similarity.masked_fill(correct, -torch.inf).amax(1)
    margin = (positive - negative).masked_fill(~(torch.isfinite(positive) & torch.isfinite(negative)), torch.nan)
    reciprocal = (1 / (1 + ((similarity >= positive[:, None]) & ~correct).sum(1))).masked_fill(~torch.isfinite(positive), 0)
    above = torch.where(reciprocal > 0, 1 / reciprocal - 1, torch.nan)
    return {
        "same": float(same.mean()),
        "different": float(torch.nanmean(different)),
        "pck": float(hit.float().mean()),
        "margin": float(torch.nanmean(margin)),
        "reciprocal_rank": float(reciprocal.mean()),
        "patches_above_true": float(torch.nanmean(above)),
        "true_ahead": float(margin[torch.isfinite(margin)].gt(0).float().mean()) if torch.isfinite(margin).any() else float("nan"),
        "n": int(len(source)),
        "hit": hit.detach().cpu().numpy(),
    }


def seed_objects(table, arm, key):
    return {row["object"]: row[key] for row in table[arm]}


def contrast(local_table, other_table, key, rng, relative=False):
    objects = [row["object"] for row in local_table]
    local = np.array([seed_objects(local_table, "local", key)[obj] for obj in objects])
    other = np.array([seed_objects(other_table, "control", key)[obj] if "control" in seed_objects(other_table, "control", key) else seed_objects(other_table, "global", key)[obj] for obj in objects])
    return local, other


def stack_metric(tables, arm, key):
    seeds = []
    objects = [row["object"] for row in tables["0"][arm]]
    for seed in ("0", "1", "2"):
        lookup = seed_objects(tables[seed], arm, key)
        seeds.append([lookup[obj] for obj in objects])
    return objects, np.mean(seeds, axis=0), np.asarray(seeds, dtype=np.float64)


def relative_block(tables, baseline, rng):
    objects, local_same, seeds_same = stack_metric(tables, "local", "same")
    _, base_same, base_seeds_same = stack_metric(tables, baseline, "same")
    _, local_diff, seeds_diff = stack_metric(tables, "local", "different")
    _, base_diff, base_seeds_diff = stack_metric(tables, baseline, "different")
    absolute_same = base_same - local_same
    absolute_diff = base_diff - local_diff
    relative_same = absolute_same / base_same
    relative_diff = absolute_diff / base_diff
    ratio_base = base_same / base_diff
    ratio_local = local_same / local_diff
    per_seed = []
    for seed in range(3):
        abs_same = base_seeds_same[seed] - seeds_same[seed]
        abs_diff = base_seeds_diff[seed] - seeds_diff[seed]
        rel_same = abs_same / base_seeds_same[seed]
        rel_diff = abs_diff / base_seeds_diff[seed]
        per_seed.append({
            "absolute_same": bootstrap(abs_same, rng),
            "absolute_different": bootstrap(abs_diff, rng),
            "relative_same": bootstrap(rel_same, rng),
            "relative_different": bootstrap(rel_diff, rng),
            "relative_same_minus_different": bootstrap(rel_same - rel_diff, rng),
            "ratio_change": bootstrap(seeds_same[seed] / seeds_diff[seed] - base_seeds_same[seed] / base_seeds_diff[seed], rng),
            "objects_relative_same_larger": int(np.sum(rel_same > rel_diff)),
        })
    return {
        "objects": objects,
        "absolute_same": bootstrap(absolute_same, rng),
        "absolute_different": bootstrap(absolute_diff, rng),
        "relative_same": bootstrap(relative_same, rng),
        "relative_different": bootstrap(relative_diff, rng),
        "relative_same_minus_different": bootstrap(relative_same - relative_diff, rng),
        "ratio_base": float(ratio_base.mean()),
        "ratio_local": float(ratio_local.mean()),
        "ratio_change": bootstrap(ratio_local - ratio_base, rng),
        "per_seed": per_seed,
        "per_object": [
            {
                "object": obj,
                "absolute_same": float(absolute_same[i]),
                "absolute_different": float(absolute_diff[i]),
                "relative_same": float(relative_same[i]),
                "relative_different": float(relative_diff[i]),
                "ratio_base": float(ratio_base[i]),
                "ratio_local": float(ratio_local[i]),
            }
            for i, obj in enumerate(objects)
        ],
    }


def rank_block(tables, baseline, rng):
    result = {}
    for key in ("margin", "reciprocal_rank", "patches_above_true", "true_ahead", "pck", "same"):
        _, local, _ = stack_metric(tables, "local", key)
        _, base, _ = stack_metric(tables, baseline, key)
        result[key] = bootstrap(local - base, rng)
    return result


def main():
    rng = np.random.default_rng(0)
    order, navi, navi_flips = navi_tables()
    navi_summary = {}
    for baseline in ("control", "global"):
        # reuse the YCB helper by reshaping NAVI into the same nested dict, without "different"
        converted = {}
        for seed, arms in navi.items():
            converted[seed] = arms
        navi_summary[baseline] = {
            "distance_and_rank": rank_block(converted, baseline, rng),
        }
        objects, local_same, seed_same = stack_metric(converted, "local", "same")
        _, base_same, base_seed_same = stack_metric(converted, baseline, "same")
        relative = (base_same - local_same) / base_same
        per_seed = []
        for seed in range(3):
            rel = (base_seed_same[seed] - seed_same[seed]) / base_seed_same[seed]
            per_seed.append(bootstrap(rel, rng))
        navi_summary[baseline]["relative_same"] = bootstrap(relative, rng)
        navi_summary[baseline]["relative_same_per_seed"] = per_seed
        navi_summary[baseline]["per_object_relative_same"] = [
            {"object": obj, "relative_same": float(relative[i]), "absolute_same": float((base_same - local_same)[i])}
            for i, obj in enumerate(objects)
        ]
    ycb, ycb_flips = ycb_per_seed()
    payload = {
        "label": "exploratory",
        "failure_call_unchanged": True,
        "locked_absolute_test_still_failed": True,
        "navi_source": "selective_half/navi points.npz columns aligned_squared_distance, pck14, endpoint_px, cosine_margin, reciprocal_rank",
        "ycb_source": "same locked pairs as results.json; per-seed values were not in that file and were read again",
        "navi_flips_local_versus_control": navi_flips,
        "navi": navi_summary,
        "ycb_flips_local_versus_control": ycb_flips,
        "ycb_versus_control": relative_block(ycb, "control", rng),
        "ycb_versus_global": relative_block(ycb, "global", rng),
        "ycb_rank_versus_control": rank_block(ycb, "control", rng),
        "ycb_rank_versus_global": rank_block(ycb, "global", rng),
    }
    (OUT / "exploratory.json").write_text(json.dumps(payload, indent=2) + "\n")
    brief = {
        "ycb_versus_control_relative": payload["ycb_versus_control"]["relative_same_minus_different"],
        "ycb_versus_control_ratio": payload["ycb_versus_control"]["ratio_change"],
        "ycb_rank_margin": payload["ycb_rank_versus_control"]["margin"],
        "ycb_rank_above": payload["ycb_rank_versus_control"]["patches_above_true"],
        "ycb_pck": payload["ycb_rank_versus_control"]["pck"],
        "ycb_flips": ycb_flips,
        "navi_relative_same": payload["navi"]["control"]["relative_same"],
        "navi_margin": payload["navi"]["control"]["distance_and_rank"]["margin"],
        "navi_above": payload["navi"]["control"]["distance_and_rank"]["patches_above_true"],
        "navi_pck": payload["navi"]["control"]["distance_and_rank"]["pck"],
        "navi_flips": navi_flips,
    }
    print(json.dumps(brief, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
