"""Context ridge for the saved optimized residual. The encoder stays frozen.

Five Proposed views, offsets -2..+2, predict the center residual with the
existing alpha-1 ridge. No new network and no second regularization.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from diagnose_residual_prediction import cosine, residual_error, ridge_predict, unit  # noqa: E402
from distill_target_features import (  # noqa: E402
    FEATURE_CACHE,
    MANIFEST,
    OUT as DISTILL_OUT,
    STAGE1_TARGET,
    score_candidate,
)
from eval_temporal_cache import apply_filter, context, load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.masked_center import MOVING_AVERAGE, QUADRATIC  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "context_residual"
PROPOSED_WEIGHTS = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
OFFSETS = (-2, -1, 0, 1, 2)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(value):
        if isinstance(value, dict):
            return {str(key): plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        return value

    path.write_text(json.dumps(plain(payload), indent=2) + "\n")


def collect_context(features: np.ndarray, target: np.ndarray, rows: list[dict]) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    inputs = []
    labels = []
    positions = []
    for index, row in enumerate(rows):
        available = {azimuth for azimuth in range(72) if azimuth not in ROI_AZIMUTHS}
        for center in range(72):
            chosen = context(center, bool(row["closed"]), available, OFFSETS)
            if chosen is None:
                continue
            inputs.append(np.concatenate([features[index, azimuth] for azimuth in chosen]))
            labels.append(target[index, center] - features[index, center])
            positions.append((index, center))
    return np.stack(inputs), np.stack(labels), positions


def place(base: np.ndarray, positions: list[tuple[int, int]], delta: np.ndarray, keep: set[tuple[int, int]] | None) -> np.ndarray:
    corrected = np.array(base, copy=True)
    for (index, center), change in zip(positions, delta):
        if keep is not None and (index, center) not in keep:
            continue
        corrected[index, center] = base[index, center] + change
    return unit(corrected)


def nonoverlapping(positions: list[tuple[int, int]], rows: list[dict]) -> set[tuple[int, int]]:
    by_family: dict[int, list[int]] = {}
    for index, center in positions:
        by_family.setdefault(index, []).append(center)
    kept = set()
    for index, centers in by_family.items():
        chosen: list[int] = []
        circular = bool(rows[index]["closed"])
        for center in sorted(centers):
            if any(_separated(center, previous, circular) < 5 for previous in chosen):
                continue
            chosen.append(center)
            kept.add((index, center))
    return kept


def _separated(left: int, right: int, circular: bool) -> int:
    gap = abs(int(left) - int(right))
    if circular:
        gap = min(gap, 72 - gap)
    return gap


def as_table(array: np.ndarray, rows: list[dict]) -> dict:
    return {(row["spin_id"], azimuth): array[index, azimuth] for index, row in enumerate(rows) for azimuth in range(72)}


def brief(score: dict) -> dict:
    return {
        "passed": score["passed"],
        "windows": score["windows_scored"],
        "d5": score["d5"]["point"],
        "d5_upper": score["d5"]["upper95_one_sided"],
        "p95_upper": score["p95"]["upper95_one_sided"],
        "excess_relative": score["direction"]["excess"]["relative"],
        "excess_ci95": score["direction"]["excess"]["ci95"],
        "excess_pass": score["direction"]["excess"]["passes_10"],
        "fixed_e_relative": score["direction"]["paired"]["relative"],
        "fixed_e_ci95": score["direction"]["paired"]["ci95"],
        "fixed_e_pass": score["direction"]["paired"]["passes_10"],
        "jerk_relative": score["direction"]["jerk"]["relative"],
        "jerk_ci95": score["direction"]["jerk"]["ci95"],
        "jerk_pass": score["direction"]["jerk"]["passes_10"],
        "rank_ratio": score["preservation"]["rank_ratio"],
        "variance_ratio": score["preservation"]["variance_ratio"],
        "d90_ratio": score["preservation"]["d90_ratio"],
        "within_ratio": score["preservation"]["within_ratio"],
        "preservation_pass": score["preservation"]["passed"],
    }


def solve_quality(train_x: np.ndarray, train_y: np.ndarray) -> float:
    mean = train_x.mean(axis=0, keepdims=True)
    centered = train_x - mean
    gram = centered.T @ centered + np.eye(centered.shape[1])
    weight = np.linalg.solve(gram, centered.T @ train_y)
    rhs = centered.T @ train_y
    return float(np.linalg.norm(gram @ weight - rhs) / np.linalg.norm(rhs))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    proposed_before = (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size)
    confirmation = set(json.loads((ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json").read_text())["protocol"]["confirmation_split"]["families"])
    stored = np.load(DISTILL_OUT / "train_targets.npz")
    train_proposed = stored["proposed"].astype(np.float64)
    train_optimized = stored["optimized"].astype(np.float64)
    manifest = json.loads(MANIFEST.read_text())
    train_rows = family_rows(list(manifest["families"]))
    if [row["spin_id"] for row in train_rows] != [str(spin) for spin in stored["spins"]]:
        raise RuntimeError("the train cache is not in manifest order")
    if {row["family"] for row in train_rows} & confirmation:
        raise RuntimeError("a train family is in the confirmation split")
    dev_names = choose_families()["internal_dev"]
    dev_rows = family_rows(dev_names)
    if {row["family"] for row in dev_rows} & {row["family"] for row in train_rows} or {row["family"] for row in dev_rows} & confirmation:
        raise RuntimeError("internal-dev is not disjoint from train and confirmation")
    cached = load_proposed()
    payload = np.load(FEATURE_CACHE, allow_pickle=True)
    frozen = {
        (str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64)
        for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])
    }
    dev_spins = [row["spin_id"] for row in dev_rows]
    dev_proposed = np.stack([[cached[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float64)
    dev_frozen = np.stack([[frozen[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float64)
    dev_target = torch_load_target()
    if dev_target.shape != dev_proposed.shape:
        raise RuntimeError("the saved internal-dev target is misaligned")
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    dev_pairs = load_pair_table(set(dev_spins))
    windows = collect_windows(dev_rows, dev_pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(windows)}")
    train_x, train_y, train_positions = collect_context(train_proposed, train_optimized, train_rows)
    dev_x, dev_y, dev_positions = collect_context(dev_proposed, dev_target, dev_rows)
    print(json.dumps({"stage": "fit", "train_contexts": len(train_positions), "dev_contexts": len(dev_positions), "input_dim": int(train_x.shape[1])}), flush=True)
    context_dev, context_train = ridge_predict(train_x, train_y, dev_x)
    single_dev, single_train = ridge_predict(train_proposed.reshape(-1, 768), (train_optimized - train_proposed).reshape(-1, 768), dev_proposed.reshape(-1, 768))
    quality = solve_quality(train_x, train_y)
    dense = place(dev_proposed, dev_positions, context_dev, None)
    sparse_keep = nonoverlapping(dev_positions, dev_rows)
    sparse = place(dev_proposed, dev_positions, context_dev, sparse_keep)
    single = unit(dev_proposed + single_dev.reshape(dev_proposed.shape))
    proposed_table = as_table(dev_proposed, dev_rows)
    frozen_table = as_table(dev_frozen, dev_rows)
    moving_table, moving_stats = apply_filter(proposed_table, dev_rows, MOVING_AVERAGE, OFFSETS, False)
    quadratic_table, quadratic_stats = apply_filter(proposed_table, dev_rows, QUADRATIC, OFFSETS, False)
    if moving_stats["replaced"] != quadratic_stats["replaced"] or moving_stats["replaced"] != len(dev_positions):
        raise RuntimeError("the multi-view methods did not share the context mask")
    methods = {
        "single_image_ridge": single,
        "context_ridge": dense,
        "moving_average": stack_table(moving_table, dev_rows),
        "quadratic": stack_table(quadratic_table, dev_rows),
        "context_ridge_nonoverlapping": sparse,
    }
    scores = {}
    for name, array in methods.items():
        scores[name] = score_candidate(proposed_table, array.astype(np.float32), frozen_table, dev_rows, dev_pairs, low, high, windows, dev_spins)
        print(json.dumps({"stage": "scored", "method": name, "passed": scores[name]["passed"]}), flush=True)
    family_index, center_index = np.array([item[0] for item in dev_positions]), np.array([item[1] for item in dev_positions])
    eligible = residual_error(dev_y, context_dev)
    single_on_eligible = residual_error(dev_y, single_dev[family_index * 72 + center_index])
    zero_on_eligible = residual_error(dev_y, np.zeros_like(dev_y))
    passed = bool(scores["context_ridge"]["passed"])
    retrieval = None
    if passed:
        retrieval = catalog_retrieval(dev_rows, dense, dev_proposed)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size) != proposed_before:
        raise RuntimeError("a protected file changed")
    report = {
        "encoder_updated": False,
        "ridge": "center the concatenated five Proposed views, no intercept, alpha 1",
        "offsets": list(OFFSETS),
        "input_dim": int(train_x.shape[1]),
        "train_contexts": len(train_positions),
        "dev_contexts": len(dev_positions),
        "nonoverlapping_contexts": len(sparse_keep),
        "solve_relative_residual": quality,
        "train_r2": {
            "single_image": residual_error((train_optimized - train_proposed).reshape(-1, 768), single_train)["r2"],
            "context": residual_error(train_y, context_train)["r2"],
        },
        "dev_residual_on_shared_contexts": {
            "zero": zero_on_eligible,
            "single_image": single_on_eligible,
            "context": eligible,
        },
        "dev_cosine_to_target_on_shared_contexts": {
            "proposed": cosine(dev_proposed[family_index, center_index], dev_target[family_index, center_index]),
            "single_image": cosine(single[family_index, center_index], dev_target[family_index, center_index]),
            "context": cosine(dense[family_index, center_index], dev_target[family_index, center_index]),
        },
        "geometry": {name: brief(score) for name, score in scores.items()},
        "overlap_diagnosis": {
            "dense_jerk_relative": scores["context_ridge"]["direction"]["jerk"]["relative"],
            "nonoverlapping_jerk_relative": scores["context_ridge_nonoverlapping"]["direction"]["jerk"]["relative"],
            "dense_excess_relative": scores["context_ridge"]["direction"]["excess"]["relative"],
            "nonoverlapping_excess_relative": scores["context_ridge_nonoverlapping"]["direction"]["excess"]["relative"],
            "dense_fixed_e_relative": scores["context_ridge"]["direction"]["paired"]["relative"],
            "nonoverlapping_fixed_e_relative": scores["context_ridge_nonoverlapping"]["direction"]["paired"]["relative"],
            "context_learns_residual": bool(eligible["r2"] is not None and eligible["r2"] > 0 and eligible["r2"] > single_on_eligible["r2"]),
        },
        "catalog_retrieval": retrieval,
        "succeeded": passed,
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "report.json", report)
    print(json.dumps({"passed": passed, "context_r2": eligible["r2"], "single_r2": single_on_eligible["r2"], "seconds": round(report["seconds"], 1)}), flush=True)


def stack_table(table: dict, rows: list[dict]) -> np.ndarray:
    return np.stack([[table[(row["spin_id"], azimuth)] for azimuth in range(72)] for row in rows])


def torch_load_target() -> np.ndarray:
    import torch

    return torch.load(STAGE1_TARGET, map_location="cpu", weights_only=True).numpy().astype(np.float64)


def catalog_retrieval(rows: list[dict], queries: np.ndarray, proposed_queries: np.ndarray) -> dict:
    from eval_catalog_retrieval import catalog_for, contrast, encode_pair, family_retrieval, listing_of, macro  # noqa: WPS433
    from pilot_whole_partial import catalog_canvas, official_crop  # noqa: WPS433

    items = listing_of({row["spin_id"] for row in rows})
    gallery_rows, _excluded = catalog_for({row["family"] for row in rows}, {row["spin_id"]: items[row["spin_id"]] for row in rows})
    images = [catalog_canvas(row["path"]) for row in gallery_rows]
    probe = official_crop(rows[0]["spin_id"], 0, rows[0]["square"])
    gallery, match = encode_pair(images, probe, proposed_queries[0, 0], "proposed")
    if match < 0.999:
        raise RuntimeError("the catalog encoder does not match the Proposed feature")
    query_items = [items[row["spin_id"]] for row in rows]
    gallery_ids = [row["item_id"] for row in gallery_rows]
    context_scores = family_retrieval(queries, query_items, gallery, gallery_ids)
    proposed_scores = family_retrieval(proposed_queries, query_items, gallery, gallery_ids)
    return {
        "cache_match_cosine": match,
        "gallery_images": len(gallery_rows),
        "context": macro(context_scores),
        "proposed": macro(proposed_scores),
        "context_minus_proposed": contrast(proposed_scores, context_scores),
    }


if __name__ == "__main__":
    main()
