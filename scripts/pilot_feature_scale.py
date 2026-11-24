"""One 1,000-step feature-scale pilot on fixed MA-5.

The audit stays inside ABO train. Official ABO validation and CORe50
development are scored only after the checkpoint is fixed. Test and DAVIS
stay closed, and the official selection file is not written.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_frozen_baseline import DEV_OBJECTS, _collapse_sample, _load_features, _protocol_from_cache  # noqa: E402
from pilot_masked_center import (  # noqa: E402
    attach_split,
    load_catalog,
    load_listing_fields,
    load_records,
    shared_spin_images,
)
from select_smoothie import core50_protocol  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.data.masked_center_split import family_key, group_families, leakage_issues  # noqa: E402
from smoothie.engine.benchmarks import average_object_then_session, evaluate_abo, evaluate_core50  # noqa: E402
from smoothie.engine.feature_scale import (  # noqa: E402
    BATCH_FAMILIES,
    assert_positive_separated,
    build_ranking_schedule,
    hard_negative_index,
    moving_average,
    positive_candidates,
    ranking_loss,
    window_frames,
)
from smoothie.engine.masked_center import window_neighbors  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores  # noqa: E402
from smoothie.models.feature_scale import FeatureScale  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "feature_scale"
MASKED = ROOT / "outputs" / "smoothie_analysis" / "masked_center"
FEATURES = MASKED / "features.npz"
MANIFEST = MASKED / "manifest.json"
BASELINE = ROOT / "outputs" / "frozen_baseline"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
STEPS = 1000
SEED = 0
LR = 0.01
DRAWS = 2000
MAP_GAIN = 0.005
METHODS = ("frozen", "ma5", "learned")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def protocol_record() -> dict:
    return {
        "method": "feature_scale_on_fixed_ma5",
        "trainable_parameters": 768,
        "scale": "2^tanh(a)",
        "scale_range": [0.5, 2.0],
        "initialization": 0,
        "loss": "batch mean softplus(-min(m(q), m(q')) / 0.1)",
        "positive": "same spin, no shared source frame with either query window",
        "negative": "hardest other-family gallery window by fixed MA-5 cosine",
        "optimizer": {"name": "Adam", "lr": LR, "weight_decay": 0},
        "steps": STEPS,
        "batch_families": BATCH_FAMILIES,
        "pair_mix": "4 small then 1 moderate when both exist",
        "seed": SEED,
        "dtype": "float32",
        "split_source": str(MANIFEST.relative_to(ROOT)),
        "feature_cache": str(FEATURES.relative_to(ROOT)),
        "coverage_rule": {"fit_families": 100, "holdout_families": 30, "both_query_kinds": True},
        "official_gate": {
            "d5_below_frozen": True,
            "rank_and_variance_at_least": 0.9,
            "retrieval_drop_limit": 0.03,
        },
        "added_value": {
            "same_category_mAP_gain": MAP_GAIN,
            "against": ["frozen", "ma5"],
            "paired_ci_lower_bound": "> 0",
            "recall_at_least_ma5": True,
            "listed_mAP_bar": 0.39999,
        },
        "uses_test_or_davis": False,
        "selection_file_modified": False,
    }


def complete_windows(catalog: dict, spin_id: str, closed: bool) -> dict[int, frozenset[int]]:
    available = {int(azimuth) for azimuth in catalog[spin_id]["passed"]}
    windows = {}
    for azimuth in sorted(available):
        frames = window_frames(azimuth, closed, available)
        if frames is not None:
            windows[azimuth] = frames
    return windows


def valid_examples(catalog: dict, spins: list[str], closed: dict[str, bool]) -> dict:
    near: dict[str, list] = defaultdict(list)
    mid: dict[str, list] = defaultdict(list)
    candidates: dict[tuple, list[int]] = {}
    reasons = {"missing_query_window": 0, "missing_partner_window": 0, "no_disjoint_positive": 0, "accepted_near": 0, "accepted_mid": 0}
    family_hit = set()
    positive_counts = []
    for spin_id in spins:
        windows = complete_windows(catalog, spin_id, closed[spin_id])
        row = catalog[spin_id]
        for kind, pool in (("near", row["near"]), ("mid", row["mid"])):
            for pair in pool:
                left, right = int(pair[0]), int(pair[1])
                if left not in windows:
                    reasons["missing_query_window"] += 1
                    continue
                if right not in windows:
                    reasons["missing_partner_window"] += 1
                    continue
                found = positive_candidates(windows[left], windows[right], windows)
                if not found:
                    reasons["no_disjoint_positive"] += 1
                    continue
                item = [spin_id, left, right]
                (near if kind == "near" else mid)[spin_id].append(item)
                candidates[(spin_id, left, right)] = found
                positive_counts.append(len(found))
                reasons["accepted_near" if kind == "near" else "accepted_mid"] += 1
                family_hit.add(spin_id)
    counts = np.asarray(positive_counts, dtype=np.int32)
    summary = {
        "spins_with_example": len(family_hit),
        "positive_candidates_min": None if len(counts) == 0 else int(counts.min()),
        "positive_candidates_median": None if len(counts) == 0 else float(np.median(counts)),
        "positive_candidates_max": None if len(counts) == 0 else int(counts.max()),
    }
    return {"near": near, "mid": mid, "candidates": candidates, "reasons": reasons, "summary": summary}


def by_family(spins: list[str], family_of: dict[str, str], examples: dict) -> dict:
    near = defaultdict(list)
    mid = defaultdict(list)
    for spin_id in spins:
        family = family_of[spin_id]
        near[family].extend(examples["near"].get(spin_id, []))
        mid[family].extend(examples["mid"].get(spin_id, []))
    return {"near": near, "mid": mid}


def audit(catalog: dict) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    spins = manifest["fit_spins"] + manifest["holdout_spins"]
    stored = load_records(set(spins))
    records = load_listing_fields(set(spins))
    attach_split(records, stored)
    families = group_families(records)
    family_of = {spin_id: family_key(records[spin_id]) for spin_id in records}
    split = {
        "fit_families": manifest["fit_families"],
        "holdout_families": manifest["holdout_families"],
        "fit_spins": manifest["fit_spins"],
        "holdout_spins": manifest["holdout_spins"],
    }
    issues = leakage_issues(records, split)
    if set(manifest["fit_families"]) != {family_of[spin_id] for spin_id in manifest["fit_spins"]}:
        issues.append("manifest fit families do not match listing family keys")
    if set(manifest["holdout_families"]) != {family_of[spin_id] for spin_id in manifest["holdout_spins"]}:
        issues.append("manifest holdout families do not match listing family keys")
    expected_fit = [spin_id for family in manifest["fit_families"] for spin_id in families[family]]
    expected_hold = [spin_id for family in manifest["holdout_families"] for spin_id in families[family]]
    if expected_fit != manifest["fit_spins"] or expected_hold != manifest["holdout_spins"]:
        issues.append("manifest spin order does not match the family grouping")
    closed = {spin_id: bool(stored[spin_id].get("closed_index")) for spin_id in spins}
    fit_examples = valid_examples(catalog, manifest["fit_spins"], closed)
    hold_examples = valid_examples(catalog, manifest["holdout_spins"], closed)
    fit_bank = by_family(manifest["fit_spins"], family_of, fit_examples)
    hold_bank = by_family(manifest["holdout_spins"], family_of, hold_examples)
    fit_ready = [family for family in manifest["fit_families"] if fit_bank["near"][family] or fit_bank["mid"][family]]
    hold_ready = [family for family in manifest["holdout_families"] if hold_bank["near"][family] or hold_bank["mid"][family]]
    both_kinds = fit_examples["reasons"]["accepted_near"] > 0 and fit_examples["reasons"]["accepted_mid"] > 0
    coverage_ok = (
        not issues
        and shared_spin_images(set(spins)) == 0
        and len(fit_ready) >= 100
        and len(hold_ready) >= 30
        and len(fit_ready) >= BATCH_FAMILIES
        and both_kinds
    )
    report = {
        "fit_families": len(manifest["fit_families"]),
        "holdout_families": len(manifest["holdout_families"]),
        "fit_families_with_example": len(fit_ready),
        "holdout_families_with_example": len(hold_ready),
        "fit_reasons": fit_examples["reasons"],
        "holdout_reasons": hold_examples["reasons"],
        "fit_positive_pool": fit_examples["summary"],
        "holdout_positive_pool": hold_examples["summary"],
        "both_query_kinds": both_kinds,
        "leakage_issues": issues,
        "shared_spin_view_images": shared_spin_images(set(spins)),
        "coverage_ok": bool(coverage_ok),
        "uses_validation": False,
        "uses_test_or_davis": False,
    }
    bundle = {
        "report": report,
        "manifest": manifest,
        "closed": closed,
        "family_of": family_of,
        "fit_bank": fit_bank,
        "fit_candidates": fit_examples["candidates"],
        "fit_windows": None,
    }
    return bundle


def load_table() -> tuple[list[str], np.ndarray]:
    payload = np.load(FEATURES, allow_pickle=False)
    spins = [str(item) for item in payload["spin_id"].tolist()]
    table = np.array(payload["cls"], dtype=np.float32, copy=True)
    payload.close()
    return spins, table


def feature_issues(table: np.ndarray, spins: list[str], needed: list[str], catalog: dict) -> list[str]:
    issues = []
    index = {spin_id: position for position, spin_id in enumerate(spins)}
    missing = [spin_id for spin_id in needed if spin_id not in index]
    if missing:
        issues.append(f"{len(missing)} fit spins are absent from the reused cache")
        return issues
    if table.ndim != 3 or table.shape[1:] != (72, 768) or not np.isfinite(table).all():
        issues.append(f"unexpected cache {table.shape} {table.dtype}")
    for spin_id in needed:
        azimuths = [int(azimuth) for azimuth in catalog[spin_id]["passed"]]
        norms = np.linalg.norm(table[index[spin_id], azimuths], axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-3):
            issues.append(f"{spin_id} cached CLS is not unit length")
            break
    return issues


def precompute(table: np.ndarray, spins: list[str], needed: list[str], catalog: dict, closed: dict[str, bool]) -> dict:
    index = {spin_id: position for position, spin_id in enumerate(spins)}
    vectors = {}
    frames = {}
    for spin_id in needed:
        row = table[index[spin_id]]
        available = {int(azimuth) for azimuth in catalog[spin_id]["passed"]}
        for azimuth in sorted(available):
            neighbors = window_neighbors(azimuth, closed[spin_id], available)
            owned = window_frames(azimuth, closed[spin_id], available)
            if neighbors is None or owned is None:
                continue
            stacked = np.stack([row[item] for item in neighbors])
            vectors[(spin_id, azimuth)] = moving_average(row[azimuth], stacked)
            frames[(spin_id, azimuth)] = owned
    return {"vectors": vectors, "frames": frames}


def separated(schedule: dict, frames: dict[tuple, frozenset[int]]) -> None:
    for index in range(len(schedule["spin"])):
        spin_id = str(schedule["spin"][index])
        query = frames[(spin_id, int(schedule["query"][index]))]
        partner = frames[(spin_id, int(schedule["partner"][index]))]
        positive = frames[(spin_id, int(schedule["positive"][index]))]
        assert_positive_separated(query, partner, positive)


def batch_vectors(schedule: dict, vectors: dict, start: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = {"query": [], "partner": [], "positive": []}
    for offset in range(BATCH_FAMILIES):
        index = start + offset
        spin_id = str(schedule["spin"][index])
        for field in rows:
            rows[field].append(vectors[(spin_id, int(schedule[field][index]))])
    tensors = [torch.from_numpy(np.stack(rows[field])).to(device=device, dtype=torch.float32) for field in ("query", "partner", "positive")]
    return tensors[0], tensors[1], tensors[2]


def implementation_checks(model: FeatureScale, schedule: dict, vectors: dict, frames: dict, device: torch.device) -> dict:
    separated(schedule, frames)
    query, partner, positive = batch_vectors(schedule, vectors, 0, device)
    families = [str(item) for item in schedule["family"][:BATCH_FAMILIES]]
    if len(set(families)) != BATCH_FAMILIES:
        raise RuntimeError("the first batch repeats a family")
    scales = model.scales()
    if not torch.allclose(scales, torch.ones_like(scales)):
        raise RuntimeError("initial scales are not 1")
    with torch.no_grad():
        scaled = model(query)
    if not torch.allclose(scaled, query, atol=1e-5):
        raise RuntimeError("initial output does not match MA-5")
    with torch.no_grad():
        base_rank = torch.argsort(query @ positive.mT, dim=1)
        scaled_rank = torch.argsort(scaled @ model(positive).mT, dim=1)
    if not torch.equal(base_rank, scaled_rank):
        raise RuntimeError("initial ranking does not match MA-5")
    index = hard_negative_index(query, partner, positive)
    if torch.any(index == torch.arange(BATCH_FAMILIES, device=device)):
        raise RuntimeError("a negative came from the same family")
    if any(families[int(item)] == families[position] for position, item in enumerate(index.tolist())):
        raise RuntimeError("a negative family was not distinct")
    negative = positive[index]
    loss = ranking_loss(model(query), model(partner), model(positive), model(negative))
    swapped = ranking_loss(model(partner), model(query), model(positive), model(negative))
    if not torch.allclose(loss, swapped):
        raise RuntimeError("swapping the two queries changes the loss")
    loss.backward()
    gradient_norm = float(model.a.grad.norm())
    if not torch.isfinite(model.a.grad).all():
        raise RuntimeError("scale gradient is not finite")
    if gradient_norm == 0.0:
        raise RuntimeError("scale gradient does not reach the 768 parameters")
    if list(model.parameters()) != [model.a]:
        raise RuntimeError("training is not limited to the 768 scales")
    model.zero_grad(set_to_none=True)
    if not torch.equal(model.a, torch.zeros_like(model.a)):
        raise RuntimeError("the gradient check changed the initialization")
    overlapping = window_frames(0, True, set(range(72)))
    with torch.no_grad():
        try:
            assert_positive_separated(overlapping, overlapping, overlapping)
        except RuntimeError:
            rejected = True
        else:
            rejected = False
    if not rejected:
        raise RuntimeError("an overlapping positive passed the check")
    return {"initial_loss": float(loss.detach()), "initial_grad_norm": gradient_norm}


def train(model: FeatureScale, schedule: dict, vectors: dict, device: torch.device) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    history = OUT / "history.jsonl"
    if history.exists():
        history.unlink()
    progress = tqdm(range(STEPS), desc="feature-scale", unit="step", mininterval=0.5, dynamic_ncols=True)
    started = time.time()
    for step in progress:
        start = step * BATCH_FAMILIES
        query, partner, positive = batch_vectors(schedule, vectors, start, device)
        with torch.no_grad():
            index = hard_negative_index(query, partner, positive)
        scaled_query = model(query)
        scaled_partner = model(partner)
        scaled_positive = model(positive)
        loss = ranking_loss(scaled_query, scaled_partner, scaled_positive, scaled_positive[index])
        with torch.no_grad():
            margin_query = (scaled_query * scaled_positive).sum(-1) - (scaled_query * scaled_positive[index]).sum(-1)
            margin_partner = (scaled_partner * scaled_positive).sum(-1) - (scaled_partner * scaled_positive[index]).sum(-1)
            margin = torch.minimum(margin_query, margin_partner)
            current_scales = model.scales()
            margin_mean = float(margin.mean())
            margin_min = float(margin.min())
            scale_min = float(current_scales.min())
            scale_max = float(current_scales.max())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        record = {
            "step": step + 1,
            "loss": float(loss.detach()),
            "margin_mean": margin_mean,
            "margin_min": margin_min,
            "scale_min": scale_min,
            "scale_max": scale_max,
            "near_draws": int(np.sum(schedule["kind"][start : start + BATCH_FAMILIES] == 0)),
            "families": BATCH_FAMILIES,
        }
        with history.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        progress.set_postfix(loss=f"{record['loss']:.4f}", margin=f"{record['margin_mean']:.3f}", lr=f"{LR:.2f}")
    progress.close()
    torch.save({"updates": STEPS, "model": model.state_dict()}, OUT / "checkpoint_01000.pt")
    write_json(OUT / "train_time.json", {"seconds": time.time() - started, "updates": STEPS})


def unit_vector(vector: np.ndarray) -> np.ndarray:
    return l2_normalize_rows(np.asarray(vector, dtype=np.float64).reshape(1, -1))[0]


def transform_views(views: dict[int, np.ndarray], closed: bool, mode: str, scales: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, bool]]:
    available = {azimuth for azimuth in views if azimuth not in ROI_AZIMUTHS}
    output = {}
    valid = {}
    for azimuth, center in views.items():
        if azimuth in ROI_AZIMUTHS:
            continue
        neighbors = window_neighbors(azimuth, closed, available)
        complete = neighbors is not None
        valid[azimuth] = complete
        if mode == "frozen" or not complete:
            output[azimuth] = center
            continue
        stacked = np.stack([views[item] for item in neighbors])
        base = moving_average(center, stacked)
        if mode == "learned":
            base = unit_vector(scales * base).astype(np.float32)
        output[azimuth] = base
    return output, valid


def summarize_curve(report: dict) -> dict:
    def bins(offset: int) -> dict:
        rows = []
        named = {}
        for name in ("small", "moderate", "high"):
            item = report["curve"][f"{offset}_{name}"]
            named[name] = item
            if item["mean"] is not None:
                rows.append(item["mean"])
        return {"mean_of_bin_means": None if not rows else float(np.mean(rows)), "bins": named}

    return {
        "d5_small_mean": report["primary_mean_d"],
        "d5_small_p95": report["curve"]["5_small"]["p95"],
        "d5_small_groups": report["curve"]["5_small"]["n_groups"],
        "d10": bins(10),
        "d20": bins(20),
        "d90": bins(90),
    }


def subset_protocol(protocol: dict, keep) -> dict:
    subset = {"split": "val", "groups": []}
    for group in protocol["groups"]:
        spins = []
        for spin in group["spins"]:
            spins.append({"spin_id": spin["spin_id"], "pairs": [pair for pair in spin["pairs"] if keep(pair)], "triplets": []})
        subset["groups"].append({"group_id": group["group_id"], "spins": spins})
    return subset


def score_abo(feature_maps: dict[str, dict], protocol: dict, covered: set[tuple[str, str]]) -> dict:
    metas = [json.loads(path.read_text()) for path in sorted((BASELINE / "abo_cache").glob("*.json"))]
    whole = {}
    complete = {}
    mixed = {}
    for name, features in feature_maps.items():
        report = evaluate_abo(protocol, features)
        report.pop("pair_index", None)
        collapse = _collapse_sample(features, metas)
        whole[name] = {
            **summarize_curve(report),
            "normalized_effective_rank": collapse["normalized_effective_rank"],
            "effective_rank": collapse["effective_rank"],
            "mean_variance": collapse["mean_variance"],
            "cross_object_cosine": cross_object(features, metas),
        }
        complete_report = evaluate_abo(subset_protocol(protocol, lambda pair: (pair["key_a"], pair["key_b"]) in covered), features)
        complete_report.pop("pair_index", None)
        mixed_report = evaluate_abo(subset_protocol(protocol, lambda pair: (pair["key_a"], pair["key_b"]) not in covered), features)
        mixed_report.pop("pair_index", None)
        complete[name] = summarize_curve(complete_report)
        mixed[name] = summarize_curve(mixed_report)
    return {"whole_set": whole, "complete_context": complete, "mixed_fallback": mixed}


def cross_object(features: dict[str, np.ndarray], metas: list[dict]) -> float:
    rows = []
    for meta in metas:
        azimuths = sorted(
            int(key.split(":", 1)[1])
            for key in features
            if key.startswith(meta["spin_id"] + ":") and int(key.split(":", 1)[1]) not in ROI_AZIMUTHS
        )
        rows.append(unit_vector(features[f"{meta['spin_id']}:{azimuths[0]}"]))
    matrix = np.stack(rows)
    similarity = matrix @ matrix.T
    return float(similarity[np.triu_indices(len(matrix), k=1)].mean())


def group_means(features: dict[str, np.ndarray], protocol: dict) -> list[dict]:
    rows = []
    for group in protocol["groups"]:
        spin_means = []
        spin_ids = []
        for spin in group["spins"]:
            distances = []
            for pair in spin["pairs"]:
                if int(pair["offset"]) != 5 or pair["bin"] != "small":
                    continue
                left = unit_vector(features[pair["key_a"]])
                right = unit_vector(features[pair["key_b"]])
                distances.append(float(1.0 - np.dot(left, right)))
            if distances:
                spin_means.append(float(np.mean(distances)))
                spin_ids.append(spin["spin_id"])
        if spin_means:
            rows.append({"group_id": group["group_id"], "spin_ids": spin_ids, "mean": float(np.mean(spin_means))})
    return rows


def quantile_ci(samples: np.ndarray) -> list[float]:
    low, high = np.quantile(samples, [0.025, 0.975])
    return [float(low), float(high)]


def group_bootstrap(delta: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(delta), size=(draws, len(delta)))
    samples = delta[index].mean(axis=1)
    return {"point": float(delta.mean()), "ci95": quantile_ci(samples), "n_groups": int(len(delta)), "ci_excludes_zero": bool(quantile_ci(samples)[0] > 0 or quantile_ci(samples)[1] < 0)}


def family_bootstrap(delta: np.ndarray, family_ids: list[str], draws: int = DRAWS, seed: int = SEED) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, family in enumerate(family_ids):
        groups[family].append(index)
    keys = sorted(groups)
    members = [np.asarray(groups[key], dtype=np.int64) for key in keys]
    rng = np.random.default_rng(seed)
    choice = rng.integers(0, len(keys), size=(draws, len(keys)))
    samples = np.empty(draws)
    equal = np.empty(draws)
    for draw in range(draws):
        chosen = [members[int(item)] for item in choice[draw]]
        pooled = delta[np.concatenate(chosen)]
        samples[draw] = float(pooled.mean())
        equal[draw] = float(np.mean([delta[item].mean() for item in chosen]))
    point_equal = float(np.mean([delta[item].mean() for item in members]))
    return {
        "n_families": len(keys),
        "group_weighted": {"point": float(delta.mean()), "ci95": quantile_ci(samples)},
        "family_equal": {"point": point_equal, "ci95": quantile_ci(equal)},
    }


def category_bootstrap(rows: list[dict], draws: int = DRAWS, seed: int = SEED) -> dict:
    category_of = {f"o{object_id}": category for category, objects in DEV_OBJECTS.items() for object_id in objects}
    by_key = {(row["session"], row["object_id"]): row for row in rows}
    by_category = defaultdict(list)
    for object_id in {row["object_id"] for row in rows}:
        by_category[category_of[object_id]].append(object_id)
    sessions = sorted({row["session"] for row in rows})
    rng = np.random.default_rng(seed)
    maps = np.empty(draws)
    recalls = np.empty(draws)

    def aggregate(chosen: list[str]) -> tuple[float, float]:
        session_map = []
        session_recall = []
        for session in sessions:
            session_map.append(float(np.mean([by_key[(session, object_id)]["mAP"] for object_id in chosen])))
            session_recall.append(float(np.mean([by_key[(session, object_id)]["recall_at_1"] for object_id in chosen])))
        return float(np.mean(session_map)), float(np.mean(session_recall))

    objects = [object_id for values in by_category.values() for object_id in values]
    point_map, point_recall = aggregate(objects)
    picks = {category: rng.integers(0, len(members), size=(draws, len(members))) for category, members in by_category.items()}
    ordered = list(by_category)
    for draw in range(draws):
        chosen = []
        for category in ordered:
            members = by_category[category]
            chosen.extend(members[int(item)] for item in picks[category][draw])
        maps[draw], recalls[draw] = aggregate(chosen)

    def pack(samples: np.ndarray, point: float) -> dict:
        span = quantile_ci(samples)
        return {"point": point, "ci95": span, "ci_entirely_positive": bool(span[0] > 0), "ci_includes_zero": bool(span[0] <= 0 <= span[1])}

    return {"n_objects": len(objects), "mAP": pack(maps, point_map), "recall_at_1": pack(recalls, point_recall)}


def same_category_details(features: dict[str, np.ndarray], protocol: dict) -> tuple[list[dict], dict]:
    rows = []
    ranks = []
    gaps = []
    sessions = []
    objects = []
    for session in protocol["query_sessions"]:
        for members in protocol["by_category"].values():
            subset = [item for item in protocol["gallery"] if item["object_id"] in members]
            gallery = l2_normalize_rows(np.stack([features[item["frame"]] for item in subset]))
            gallery_ids = np.asarray([item["object_id"] for item in subset])
            for object_id in members:
                frames = protocol["queries"][session][object_id]
                queries = l2_normalize_rows(np.stack([features[frame] for frame in frames]))
                score = retrieval_scores(queries, [object_id] * len(frames), gallery, gallery_ids.tolist())
                rows.append({"session": session, "object_id": object_id, "mAP": score["mAP"], "recall_at_1": score["recall_at_1"]})
                similarity = queries @ gallery.T
                order = np.argsort(-similarity, axis=1, kind="mergesort")
                relevance = gallery_ids[order] == object_id
                positive = gallery_ids == object_id
                best_positive = np.max(np.where(positive[None, :], similarity, -2.0), axis=1)
                best_negative = np.max(np.where(~positive[None, :], similarity, -2.0), axis=1)
                ranks.append(relevance.argmax(axis=1) + 1)
                gaps.append(best_positive - best_negative)
                sessions.append(np.full(len(frames), session, dtype=np.int16))
                objects.append(np.full(len(frames), object_id))
    details = {
        "session": np.concatenate(sessions),
        "object_id": np.concatenate(objects),
        "rank": np.concatenate(ranks).astype(np.int32),
        "gap": np.concatenate(gaps).astype(np.float32),
    }
    return rows, details


def sequence_tables(features: dict[str, np.ndarray], frames: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in frames:
        grouped[(row["session"], row["object_id"])].append(row)
    sequences = []
    for (session, object_id), rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda item: int(item["frame"].rsplit("_", 1)[1]))
        indices = [int(item["frame"].rsplit("_", 1)[1]) for item in ordered]
        present = set(indices)
        valid = [({index - 2, index - 1, index + 1, index + 2} <= present) for index in indices]
        sequences.append(
            {
                "session": session,
                "object_id": object_id,
                "indices": indices,
                "features": np.stack([unit_vector(features[item["frame"]]).astype(np.float32) for item in ordered]),
                "frames": [item["frame"] for item in ordered],
                "valid": np.asarray(valid),
            }
        )
    return sequences


def apply_sequence(sequence: dict, mode: str, scales: np.ndarray) -> np.ndarray:
    vectors = {int(index): sequence["features"][position] for position, index in enumerate(sequence["indices"])}
    output = np.zeros_like(sequence["features"])
    for position, index in enumerate(sequence["indices"]):
        needed = (index - 2, index - 1, index + 1, index + 2)
        if mode == "frozen" or any(item not in vectors for item in needed):
            output[position] = sequence["features"][position]
            continue
        neighbors = np.stack([vectors[item] for item in needed])
        base = moving_average(sequence["features"][position], neighbors)
        if mode == "learned":
            base = unit_vector(scales * base).astype(np.float32)
        output[position] = base
    return l2_normalize_rows(output).astype(np.float32)


def lag_means(sequences: list[dict], outputs: dict[str, list[np.ndarray]], lag: int, covered_only: bool) -> dict:
    scored = {name: [] for name in METHODS}
    kept = 0
    for index, sequence in enumerate(sequences):
        locate = {int(frame_index): position for position, frame_index in enumerate(sequence["indices"])}
        distances = {name: [] for name in METHODS}
        for position, frame_index in enumerate(sequence["indices"]):
            other = locate.get(int(frame_index) + lag)
            if other is None:
                continue
            if covered_only and not (sequence["valid"][position] and sequence["valid"][other]):
                continue
            kept += 1
            for name in METHODS:
                distances[name].append(float(1.0 - np.dot(outputs[name][index][position], outputs[name][index][other])))
        for name in METHODS:
            if distances[name]:
                scored[name].append(float(np.mean(distances[name])))
    return {name: {"mean": None if not scored[name] else float(np.mean(scored[name])), "n_sequences": len(scored[name])} for name in METHODS} | {"pairs": kept}


def rank_changes(base: np.ndarray, learned: np.ndarray) -> dict:
    return {
        "queries": int(len(base)),
        "rank1_corrected": int(np.sum((base > 1) & (learned == 1))),
        "rank1_worsened": int(np.sum((base == 1) & (learned > 1))),
        "mean_rank_base": float(base.mean()),
        "mean_rank_learned": float(learned.mean()),
        "mean_gap_base": None,
        "mean_gap_learned": None,
    }


def object_delta(base_rows: list[dict], learned_rows: list[dict]) -> list[dict]:
    base = {(row["session"], row["object_id"]): row for row in base_rows}
    learned = {(row["session"], row["object_id"]): row for row in learned_rows}
    return [
        {
            "session": session,
            "object_id": object_id,
            "mAP": learned[key]["mAP"] - base[key]["mAP"],
            "recall_at_1": learned[key]["recall_at_1"] - base[key]["recall_at_1"],
        }
        for key in base
        for session, object_id in [key]
    ]


def session_direction(rows: list[dict]) -> dict:
    output = {}
    for session in sorted({row["session"] for row in rows}):
        chosen = [row for row in rows if row["session"] == session]
        output[str(session)] = {
            "mAP": float(np.mean([row["mAP"] for row in chosen])),
            "recall_at_1": float(np.mean([row["recall_at_1"] for row in chosen])),
            "objects_mAP_up": int(sum(row["mAP"] > 0 for row in chosen)),
            "objects_recall_up": int(sum(row["recall_at_1"] > 0 for row in chosen)),
            "n_objects": len(chosen),
        }
    return output


def official_gate(learned: dict, frozen: dict, learned_retrieval: dict, frozen_retrieval: dict) -> bool:
    return bool(
        learned["d5_small_mean"] < frozen["d5_small_mean"]
        and learned["normalized_effective_rank"] >= 0.9 * frozen["normalized_effective_rank"]
        and learned["mean_variance"] >= 0.9 * frozen["mean_variance"]
        and learned_retrieval["mAP"] >= frozen_retrieval["mAP"] - 0.03
        and learned_retrieval["recall_at_1"] >= frozen_retrieval["recall_at_1"] - 0.03
    )


def decide(abo: dict, retrieval: dict, bootstrap: dict) -> dict:
    learned = abo["whole_set"]["learned"]
    frozen = abo["whole_set"]["frozen"]
    ma5 = abo["whole_set"]["ma5"]
    official = official_gate(learned, frozen, retrieval["learned"], retrieval["frozen"])
    map_frozen = retrieval["learned"]["mAP"] - retrieval["frozen"]["mAP"]
    map_ma5 = retrieval["learned"]["mAP"] - retrieval["ma5"]["mAP"]
    recall_frozen = retrieval["learned"]["recall_at_1"] - retrieval["frozen"]["recall_at_1"]
    recall_ma5 = retrieval["learned"]["recall_at_1"] - retrieval["ma5"]["recall_at_1"]
    ci_frozen = bootstrap["core50_learned_minus_frozen"]["mAP"]["ci_entirely_positive"]
    ci_ma5 = bootstrap["core50_learned_minus_ma5"]["mAP"]["ci_entirely_positive"]
    uncertain = (map_frozen >= MAP_GAIN and map_ma5 >= MAP_GAIN and recall_ma5 >= 0) and not (ci_frozen and ci_ma5)
    added = map_frozen >= MAP_GAIN and map_ma5 >= MAP_GAIN and ci_frozen and ci_ma5 and recall_ma5 >= 0
    smoother = learned["d5_small_mean"] < ma5["d5_small_mean"]
    if not official or map_ma5 < MAP_GAIN or map_frozen < MAP_GAIN or recall_ma5 < 0:
        verdict = "no_go"
        summary = "공식 기준을 못 넘었거나, MA-5 대비 mAP 추가 이득이 0.005에 못 미치거나, R@1이 MA-5보다 낮다. 이 방향은 여기서 멈춘다."
    elif uncertain:
        verdict = "no_go_uncertain"
        summary = "점추정은 기준 근처에 있지만 paired CI가 0을 포함한다. 이득은 불확실하므로 같은 dev로 설정을 바꾸지 않고 멈춘다."
    else:
        verdict = "go"
        summary = "공식 기준과 MA-5 대비 mAP 추가 이득이 모두 확인됐다."
    if recall_frozen < 0:
        recall_scope = "mAP 개선, top-1 비용 잔존" if added else "Frozen 대비 R@1은 아직 낮다"
    else:
        recall_ci = bootstrap["core50_learned_minus_frozen"]["recall_at_1"]["ci_entirely_positive"]
        recall_scope = "점추정상 trade-off 해소" if added else "Frozen 대비 R@1 점추정은 회복"
        if added and not recall_ci:
            recall_scope += ". R@1 향상 자체의 CI 하한은 0을 넘지 않는다"
    return {
        "verdict": verdict,
        "official_gate_met": official,
        "added_value_met": added,
        "gain_uncertain": uncertain or (verdict == "no_go_uncertain"),
        "smoother_than_ma5": smoother,
        "map_minus_frozen": map_frozen,
        "map_minus_ma5": map_ma5,
        "recall_minus_frozen": recall_frozen,
        "recall_minus_ma5": recall_ma5,
        "recall_scope": recall_scope,
        "summary": summary,
    }


def write_report(payload: dict) -> None:
    audit_report = payload["audit"]
    decision = payload["decision"]
    whole = payload["abo"]["whole_set"]
    retrieval = payload["core50_development"]["same_category"]
    lines = [
        "# Feature-scale 1,000-step pilot",
        "",
        "고정 MA-5 위에 특징별 배율 768개만 학습했다. 공식 selection 파일은 바꾸지 않았고, test와 DAVIS는 열지 않았다.",
        "",
        f"판정: `{decision['verdict']}`.",
        f"공식 gate: `{decision['official_gate_met']}`. MA-5 대비 추가 가치: `{decision['added_value_met']}`.",
        decision["summary"],
        decision["recall_scope"] + f". MA-5보다 smooth하다는 직접 비교는 `{decision['smoother_than_ma5']}`다.",
        "",
        "## 사전 조건",
        "",
        f"재사용한 fit/holdout family는 {audit_report['fit_families']}/{audit_report['holdout_families']}다. 유효 예시가 있는 family는 fit {audit_report['fit_families_with_example']}, holdout {audit_report['holdout_families_with_example']}다.",
        f"Fit의 비중첩 5° pair는 {audit_report['fit_reasons']['accepted_near']}개, 10° pair는 {audit_report['fit_reasons']['accepted_mid']}개다. 실제 학습 비율은 5° {payload['schedule']['near_fraction']:.3f}이다.",
        f"Leakage {audit_report['leakage_issues'] or '없음'}, spin-view 공유 {audit_report['shared_spin_view_images']}.",
        "",
        "## 같은 목록 비교",
        "",
        "| 방법 | D(5°) | rank 비율 | variance 비율 | same-cat mAP | R@1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    frozen = whole["frozen"]
    for name in METHODS:
        row = whole[name]
        score = retrieval[name]
        lines.append(
            f"| {name} | {row['d5_small_mean']:.6f} | {row['normalized_effective_rank'] / frozen['normalized_effective_rank']:.3f} | {row['mean_variance'] / frozen['mean_variance']:.3f} | {score['mAP']:.5f} | {score['recall_at_1']:.5f} |"
        )
    lines.extend(
        [
            "",
            f"same-category mAP 변화는 Frozen 대비 {decision['map_minus_frozen']:+.5f}, MA-5 대비 {decision['map_minus_ma5']:+.5f}다.",
            f"R@1 변화는 Frozen 대비 {decision['recall_minus_frozen']:+.5f}, MA-5 대비 {decision['recall_minus_ma5']:+.5f}다.",
            "수치는 `comparison.json`에 있다.",
        ]
    )
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def evaluate(scales: np.ndarray, schedule_summary: dict, audit_report: dict) -> None:
    all_closed = {}
    with RECORDS.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                all_closed[row["spin_id"]] = bool(row.get("closed_index"))
    raw = _load_features(BASELINE / "features/dinov2_vitb14/fixed.npz")
    by_spin = defaultdict(dict)
    for key, vector in raw.items():
        spin_id, azimuth = key.split(":")
        by_spin[spin_id][int(azimuth)] = unit_vector(vector).astype(np.float32)
    protocol = _protocol_from_cache()
    covered = set()
    for group in protocol["groups"]:
        for spin in group["spins"]:
            available = {azimuth for azimuth in by_spin[spin["spin_id"]] if azimuth not in ROI_AZIMUTHS}
            for pair in spin["pairs"]:
                if int(pair["offset"]) == 5 and pair["bin"] == "small":
                    # Pair endpoints are stored as degrees. The feature key suffix is the azimuth index.
                    left = window_frames(int(pair["key_a"].rsplit(":", 1)[1]), all_closed.get(spin["spin_id"], False), available)
                    right = window_frames(int(pair["key_b"].rsplit(":", 1)[1]), all_closed.get(spin["spin_id"], False), available)
                    if left is not None and right is not None:
                        covered.add((pair["key_a"], pair["key_b"]))
    feature_maps = {}
    for mode in METHODS:
        mapped = {}
        for spin_id, views in by_spin.items():
            transformed, _valid = transform_views(views, all_closed.get(spin_id, False), mode, scales)
            for azimuth, vector in transformed.items():
                mapped[f"{spin_id}:{azimuth}"] = vector
        feature_maps[mode] = mapped
    abo = score_abo(feature_maps, protocol, covered)
    published = json.loads(SELECTION.read_text())["frozen"]["primary_mean_d"]
    saved = json.loads((MASKED / "comparison.json").read_text())["abo"]["whole_set"]
    if abs(abo["whole_set"]["frozen"]["d5_small_mean"] - published) > 1e-8:
        raise RuntimeError("frozen ABO D(5) did not reproduce the official score")
    if abs(abo["whole_set"]["ma5"]["d5_small_mean"] - saved["moving_average"]["d5_small_mean"]) > 1e-6:
        raise RuntimeError("MA-5 ABO D(5) did not reproduce the saved 5-frame score")
    groups = {name: group_means(feature_maps[name], protocol) for name in METHODS}
    if abs(float(np.mean([row["mean"] for row in groups["frozen"]])) - abo["whole_set"]["frozen"]["d5_small_mean"]) > 1e-8:
        raise RuntimeError("group means do not match the official D(5)")
    family_ids = validation_families(groups["frozen"])
    order = [row["group_id"] for row in groups["frozen"]]
    aligned = {name: np.asarray([next(row["mean"] for row in groups[name] if row["group_id"] == group_id) for group_id in order]) for name in METHODS}
    core_raw = {key: unit_vector(value).astype(np.float32) for key, value in _load_features(BASELINE / "features/dinov2_vitb14/core50.npz").items()}
    core_protocol = core50_protocol()
    manifest = json.loads((BASELINE / "core50_manifest.json").read_text())
    sequences = sequence_tables(core_raw, manifest["frames"])
    outputs = {name: [] for name in METHODS}
    retrieval_features = {name: {} for name in METHODS}
    for sequence in tqdm(sequences, desc="CORe50 windows", unit="seq"):
        for mode in METHODS:
            transformed = apply_sequence(sequence, mode, scales)
            outputs[mode].append(transformed)
            for position, frame in enumerate(sequence["frames"]):
                retrieval_features[mode][frame] = transformed[position]
    retrieval = {}
    object_rows = {}
    query_store = {}
    full_gallery = {}
    for mode in METHODS:
        rows, details = same_category_details(retrieval_features[mode], core_protocol)
        object_rows[mode] = rows
        query_store[mode] = details
        retrieval[mode] = average_object_then_session(rows)
        official = evaluate_core50(core_protocol, retrieval_features[mode])
        if abs(official["same_category"]["mAP"] - retrieval[mode]["mAP"]) > 1e-8:
            raise RuntimeError("same-category mAP does not match the official scorer")
        full_gallery[mode] = {"full_gallery": official["full_gallery"], "identity_auroc": official["identity"]["identity_auroc"]}
    np.savez(
        OUT / "query_diagnostics.npz",
        session=query_store["frozen"]["session"],
        object_id=query_store["frozen"]["object_id"],
        rank_frozen=query_store["frozen"]["rank"],
        rank_ma5=query_store["ma5"]["rank"],
        rank_learned=query_store["learned"]["rank"],
        gap_frozen=query_store["frozen"]["gap"],
        gap_ma5=query_store["ma5"]["gap"],
        gap_learned=query_store["learned"]["gap"],
    )
    lags = {}
    for lag in (1, 16, 64):
        lags[str(lag)] = {"whole_set": lag_means(sequences, outputs, lag, False), "complete_context": lag_means(sequences, outputs, lag, True)}
    changes = {
        "versus_ma5": rank_changes(query_store["ma5"]["rank"], query_store["learned"]["rank"]),
        "versus_frozen": rank_changes(query_store["frozen"]["rank"], query_store["learned"]["rank"]),
    }
    changes["versus_ma5"]["mean_gap_base"] = float(query_store["ma5"]["gap"].mean())
    changes["versus_ma5"]["mean_gap_learned"] = float(query_store["learned"]["gap"].mean())
    changes["versus_frozen"]["mean_gap_base"] = float(query_store["frozen"]["gap"].mean())
    changes["versus_frozen"]["mean_gap_learned"] = float(query_store["learned"]["gap"].mean())
    frozen_delta = aligned["frozen"] - aligned["learned"]
    ma5_delta = aligned["ma5"] - aligned["learned"]
    bootstrap = {
        "abo_smoothness_gain_versus_frozen": group_bootstrap(frozen_delta),
        "abo_smoothness_gain_versus_ma5": group_bootstrap(ma5_delta),
        "abo_family_cluster_versus_frozen": family_bootstrap(frozen_delta, family_ids),
        "abo_family_cluster_versus_ma5": family_bootstrap(ma5_delta, family_ids),
        "core50_learned_minus_frozen": category_bootstrap(object_delta(object_rows["frozen"], object_rows["learned"])),
        "core50_learned_minus_ma5": category_bootstrap(object_delta(object_rows["ma5"], object_rows["learned"])),
    }
    decision = decide(abo, retrieval, bootstrap)
    stage1 = json.loads((BASELINE / "comparison.json").read_text())["abo_validation"]["dinov2_vitb14"]
    payload = {
        "trained": True,
        "updates": STEPS,
        "selection_modified": False,
        "test_or_davis_opened": False,
        "audit": audit_report,
        "schedule": schedule_summary,
        "scales": scale_summary(scales),
        "abo": abo,
        "abo_group_d5": {name: groups[name] for name in METHODS},
        "core50_development": {"same_category": retrieval, "full_and_identity": full_gallery, "lag": lags, "session_direction_learned_minus_ma5": session_direction(object_delta(object_rows["ma5"], object_rows["learned"])), "session_direction_learned_minus_frozen": session_direction(object_delta(object_rows["frozen"], object_rows["learned"]))},
        "query_rank": changes,
        "bootstrap": bootstrap,
        "saved_same_list_reference": {name: saved[name] for name in ("quadratic", "global_weights", "adaptive")},
        "stage1_same_view": {
            "fixed_crop_d5": stage1["smoothness"]["primary_mean_d"],
            "object_only_d5": stage1["object_only_smoothness"]["primary_mean_d"],
            "object_minus_fixed": stage1["object_only_smoothness"]["primary_mean_d"] - stage1["smoothness"]["primary_mean_d"],
        },
        "decision": decision,
    }
    payload["object_only_d5"] = object_only_d5(all_closed, scales)
    write_json(OUT / "comparison.json", payload)
    write_report(payload)
    print(decision["verdict"], flush=True)


def scale_summary(scales: np.ndarray) -> dict:
    return {
        "min": float(scales.min()),
        "max": float(scales.max()),
        "mean": float(scales.mean()),
        "std": float(scales.std()),
        "fraction_below_0_75": float(np.mean(scales < 0.75)),
        "fraction_above_1_25": float(np.mean(scales > 1.25)),
    }


def validation_families(groups: list[dict]) -> list[str]:
    spins = {spin_id for row in groups for spin_id in row["spin_ids"]}
    stored = load_records(spins)
    records = load_listing_fields(spins)
    attach_split(records, stored)
    family_of = {spin_id: family_key(record) for spin_id, record in records.items()}
    labels = []
    for row in groups:
        found = {family_of.get(spin_id, f"singleton:{spin_id}") for spin_id in row["spin_ids"]}
        labels.append(next(iter(found)) if len(found) == 1 else f"group:{row['group_id']}")
    return labels


def object_only_d5(closed: dict[str, bool], scales: np.ndarray) -> dict:
    path = BASELINE / "features/dinov2_vitb14/object.npz"
    if not path.exists():
        return {"scored": False, "reason": "object cache is absent"}
    raw = _load_features(path)
    by_spin = defaultdict(dict)
    for key, vector in raw.items():
        spin_id, azimuth = key.split(":")
        by_spin[spin_id][int(azimuth)] = unit_vector(vector).astype(np.float32)
    protocol = _protocol_from_cache()
    needed = [pair["key_a"] for group in protocol["groups"] for spin in group["spins"] for pair in spin["pairs"]]
    if any(key not in raw for key in needed[:20]):
        return {"scored": False, "reason": "object cache does not use the validation pair keys"}
    feature_maps = {}
    for mode in METHODS:
        mapped = {}
        for spin_id, views in by_spin.items():
            transformed, _valid = transform_views(views, closed.get(spin_id, False), mode, scales)
            for azimuth, vector in transformed.items():
                mapped[f"{spin_id}:{azimuth}"] = vector
        feature_maps[mode] = mapped
    try:
        scored = {mode: evaluate_abo(protocol, feature_maps[mode])["primary_mean_d"] for mode in METHODS}
    except KeyError:
        return {"scored": False, "reason": "object cache is missing a validation view"}
    return {"scored": True, "d5_small_mean": scored}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol_record())
    catalog = load_catalog()
    prepared = audit(catalog)
    write_json(OUT / "audit.json", prepared["report"])
    if not prepared["report"]["coverage_ok"]:
        write_json(OUT / "comparison.json", {"trained": False, "audit": prepared["report"], "verdict": "stopped_before_training"})
        (OUT / "report.md").write_text("# Feature-scale pilot\n\nCoverage 또는 leakage 조건이 학습 전에 충족되지 않아 중단했다.\n")
        print("stopped before training", flush=True)
        return
    if not args.train:
        print("audit passed; pass --train to run the pilot", flush=True)
        return
    spins, table = load_table()
    issues = feature_issues(table, spins, prepared["manifest"]["fit_spins"], catalog)
    if issues:
        raise RuntimeError("; ".join(issues))
    computed = precompute(table, spins, prepared["manifest"]["fit_spins"], catalog, prepared["closed"])
    schedule = build_ranking_schedule(
        prepared["manifest"]["fit_families"],
        prepared["fit_bank"]["near"],
        prepared["fit_bank"]["mid"],
        prepared["fit_candidates"],
        steps=STEPS,
        batch_families=BATCH_FAMILIES,
        seed=SEED,
    )
    summary = {key: schedule[key] for key in ("near_fraction", "substituted_draws", "draws_per_family_min", "draws_per_family_max")}
    summary["eligible_families"] = len(schedule["eligible_families"])
    write_json(OUT / "schedule_summary.json", summary)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    model = FeatureScale().to(device)
    checks = implementation_checks(model, schedule, computed["vectors"], computed["frames"], device)
    write_json(OUT / "implementation_checks.json", checks)
    train(model, schedule, computed["vectors"], device)
    scales = model.scales().detach().cpu().numpy()
    np.save(OUT / "scales.npy", scales)
    evaluate(scales, summary, prepared["report"])


if __name__ == "__main__":
    main()
