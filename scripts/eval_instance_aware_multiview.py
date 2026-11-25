"""Exploratory multiview category recognition for the frozen 100-step models.

Prototypes come from the instance-aware fit families. Internal-dev families
are scored with four locked, widely spaced views. No encoder training.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, sha256  # noqa: E402
from eval_instance_aware_retrieval import load_student  # noqa: E402
from pilot_whole_partial import SELECTION, official_crop  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from train_instance_aware import DISTILL, OUT, build_pool, encode_chunks, write_json  # noqa: E402

README = ROOT / "README.md"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
PRACTICAL = 0.01


def product_types() -> dict[str, str]:
    found = {}
    with RECORDS.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("product_type"):
                found[row["spin_id"]] = str(row["product_type"])
    return found


def circular(left: int, right: int) -> int:
    gap = abs(left - right) % 72
    return min(gap, 72 - gap)


def distant_four(azimuths: list[int]) -> list[int] | None:
    eligible = sorted(set(azimuths))
    if len(eligible) < 4:
        return None
    chosen = [eligible[0]]
    remaining = set(eligible[1:])
    while len(chosen) < 4:
        best = max(remaining, key=lambda azimuth: (min(circular(azimuth, item) for item in chosen), -azimuth))
        chosen.append(best)
        remaining.remove(best)
    return sorted(chosen)


def unit_mean(rows: list[np.ndarray]) -> np.ndarray:
    mean = np.mean(np.stack(rows), axis=0)
    return mean / np.linalg.norm(mean)


def encode_map(model, images: dict[tuple[str, int], np.ndarray], device: torch.device) -> dict[tuple[str, int], np.ndarray]:
    keys = list(images)
    found = {}
    for start in range(0, len(keys), 128):
        chunk = keys[start : start + 128]
        encoded = encode_chunks(model, np.stack([images[key] for key in chunk]), device, False).float().cpu().numpy()
        found.update(zip(chunk, encoded))
    return found


def balanced(correct: dict[str, np.ndarray], draw: dict[str, np.ndarray]) -> np.ndarray:
    return np.mean([correct[name][draw[name]].mean(axis=1) for name in sorted(correct)], axis=0)


def interval(delta: np.ndarray, point: float) -> dict:
    return {
        "point": point,
        "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))],
        "lower95_one_sided": float(np.quantile(delta, 0.05)),
    }


def one_sided_p(delta: np.ndarray, point: float, margin: float) -> float:
    centered = delta - point
    count = int(np.sum(centered >= point - margin))
    return (1 + count) / (1 + len(delta))


def label_for(versus_control: dict, versus_proposed: dict) -> str:
    if versus_control["ci95"][0] > PRACTICAL and versus_proposed["ci95"][0] > PRACTICAL:
        return "사전 정의한 실질 이득의 구간은 넘음. Video가 없어 Holm 확증은 하지 않음"
    if versus_control["ci95"][0] > 0 and versus_proposed["ci95"][0] > 0:
        return "유의하나 작음/실질 크기 불확실"
    if versus_control["point"] > PRACTICAL and versus_proposed["point"] > PRACTICAL:
        return "유망하나 불확실"
    return "추가 범주 식별 이득 없음"


def main() -> None:
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    pool = build_pool()
    types = product_types()
    fit_types = defaultdict(list)
    ambiguous = []
    squares = {}
    fit_views = defaultdict(list)
    catalog = json.loads((ROOT / "outputs/smoothie_train/pair_catalog.json").read_text())
    spatial = json.loads((ROOT / "outputs/smoothie_analysis/spatial_readout/split_manifest.json").read_text())
    fit = set(pool["families"])
    spins_of = defaultdict(list)
    for row in catalog["spins"]:
        family = spatial["spin_family"].get(row["spin_id"])
        if family in fit:
            spins_of[family].append(row)
    for family, rows in spins_of.items():
        found = sorted({types.get(row["spin_id"]) for row in rows if types.get(row["spin_id"])})
        if len(found) != 1:
            ambiguous.append(family)
            continue
        fit_types[found[0]].append(family)
        for row in rows:
            squares[row["spin_id"]] = row["square"]
            for azimuth in sorted(int(item) for item in row["passed"] if int(item) not in ROI_AZIMUTHS):
                fit_views[family].append((row["spin_id"], azimuth))
    from pilot_whole_partial import frame_path
    dev_rows = family_rows(choose_families()["internal_dev"])
    dev = []
    dropped = []
    for row in dev_rows:
        product = types.get(row["spin_id"])
        present = [azimuth for azimuth in range(72) if azimuth not in ROI_AZIMUTHS and frame_path(row["spin_id"], azimuth).exists()]
        views = distant_four(present)
        if product not in fit_types or views is None:
            dropped.append({"family": row["family"], "product_type": product, "views": None if views is None else len(views)})
            continue
        dev.append({"family": row["family"], "spin_id": row["spin_id"], "square": row["square"], "product_type": product, "views": views, "separation_steps": min(circular(left, right) for index, left in enumerate(views) for right in views[index + 1 :])})
    categories = sorted(fit_types)
    lock = {
        "exploratory": True,
        "official_winner": False,
        "fit_families": len(fit),
        "prototype_families": sum(len(rows) for rows in fit_types.values()),
        "ambiguous_fit_families": len(ambiguous),
        "prototype_categories": len(categories),
        "eval_families": len(dev),
        "eval_categories": len({row["product_type"] for row in dev}),
        "dropped_eval_families": len(dropped),
        "views_per_family": 4,
        "view_rule": "smallest non-ROI passed azimuth, then greedy maximum minimum circular distance, ties to the smaller azimuth",
        "prototype_rule": "mean of L2 family means, then one L2 per product type. Each family mean uses every non-ROI passed view of its fit spins.",
        "score_rule": "mean of the four views' cosines to every prototype, then the earliest category name on a tie",
        "models": {
            "frozen": "DINOv2 ViT-B/14 pretrained weights, no Proposed update",
            "proposed": sha256(DISTILL / "proposed.pt"),
            "control": sha256(OUT / "control_step100.pt"),
            "candidate": sha256(OUT / "candidate_step100.pt"),
        },
        "eval": [{key: row[key] for key in ("family", "spin_id", "product_type", "views")} for row in dev],
    }
    write_json(OUT / "multiview_lock.json", lock)
    needed = {}
    for family, pairs in fit_views.items():
        for spin_id, azimuth in pairs:
            if frame_path(spin_id, azimuth).exists():
                needed[(spin_id, azimuth)] = squares[spin_id]
    for row in dev:
        for azimuth in row["views"]:
            needed[(row["spin_id"], azimuth)] = row["square"]
    print(json.dumps({"locked": True, "fit_views": len(needed), "eval_families": len(dev), "categories": len(categories)}), flush=True)

    def load_one(key):
        spin_id, azimuth = key
        return key, official_crop(spin_id, azimuth, needed[key])

    images = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for key, image in pool.map(load_one, list(needed)):
            images[key] = image
    device = torch.device("cuda:0")
    sources = {
        "frozen": (None, False),
        "proposed": (DISTILL / "proposed.pt", False),
        "control": (OUT / "control_step100.pt", True),
        "candidate": (OUT / "candidate_step100.pt", True),
    }
    correct = {}
    predictions = {}
    for name, (path, complete) in sources.items():
        if path is None:
            from train_instance_aware import FourBlockStudent
            model = FourBlockStudent().to(device).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        else:
            model = load_student(path, device, complete)
        encoded = encode_map(model, images, device)
        del model
        torch.cuda.empty_cache()
        family_vectors = {}
        for family, pairs in fit_views.items():
            rows = [encoded[(spin_id, azimuth)] for spin_id, azimuth in pairs if (spin_id, azimuth) in encoded]
            if rows:
                family_vectors[family] = unit_mean(rows)
        prototypes = []
        for category in categories:
            prototypes.append(unit_mean([family_vectors[family] for family in fit_types[category] if family in family_vectors]))
        matrix = np.stack(prototypes)
        flags = []
        chosen = []
        for row in dev:
            views = np.stack([encoded[(row["spin_id"], azimuth)] for azimuth in row["views"]])
            scores = views @ matrix.T
            choice = categories[int(np.argmax(scores.mean(axis=0)))]
            flags.append(choice == row["product_type"])
            chosen.append(choice)
        correct[name] = flags
        predictions[name] = chosen
        print(json.dumps({"model": name, "done": True}), flush=True)
    by_model = {}
    grouped = {}
    for name, flags in correct.items():
        buckets = defaultdict(list)
        for row, flag in zip(dev, flags):
            buckets[row["product_type"]].append(float(flag))
        grouped[name] = {category: np.asarray(values, dtype=np.float64) for category, values in buckets.items()}
        by_model[name] = {category: float(np.mean(values)) for category, values in grouped[name].items()}
    active = sorted(grouped["candidate"])
    generator = np.random.default_rng(0)
    draw = {category: generator.integers(0, len(grouped["candidate"][category]), size=(10000, len(grouped["candidate"][category]))) for category in active}
    curves = {name: balanced(grouped[name], draw) for name in correct}
    point = {name: float(np.mean([by_model[name][category] for category in active])) for name in correct}
    contrasts = {
        "candidate_minus_control": interval(curves["candidate"] - curves["control"], point["candidate"] - point["control"]),
        "candidate_minus_proposed": interval(curves["candidate"] - curves["proposed"], point["candidate"] - point["proposed"]),
        "candidate_minus_frozen": interval(curves["candidate"] - curves["frozen"], point["candidate"] - point["frozen"]),
    }
    p_values = {
        comparison: {
            "margin_0": one_sided_p(curves["candidate"] - curves[reference], contrasts[comparison]["point"], 0.0),
            "margin_0.01": one_sided_p(curves["candidate"] - curves[reference], contrasts[comparison]["point"], PRACTICAL),
        }
        for comparison, reference in (("candidate_minus_control", "control"), ("candidate_minus_proposed", "proposed"))
    }
    report = {
        "exploratory": True,
        "official_winner": False,
        "holm_applied": False,
        "holm_reason": "HMDB51 was not scored, so the two-task correction is not available",
        "families": len(dev),
        "categories": len(active),
        "category_counts": {category: int(len(grouped["candidate"][category])) for category in active},
        "accuracy": point,
        "per_category": by_model,
        "contrasts": contrasts,
        "larger_comparison_p": {margin: max(item[margin] for item in p_values.values()) for margin in ("margin_0", "margin_0.01")},
        "p_values": p_values,
        "label": label_for(contrasts["candidate_minus_control"], contrasts["candidate_minus_proposed"]),
        "minimum_view_separation_degrees": int(min(row["separation_steps"] for row in dev) * 5),
        "predictions": {name: predictions[name] for name in predictions},
        "families_order": [row["family"] for row in dev],
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("README.md or selection.json changed")
    write_json(OUT / "multiview_exploratory.json", report)
    print(json.dumps({"accuracy": point, "label": report["label"], "contrasts": contrasts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
