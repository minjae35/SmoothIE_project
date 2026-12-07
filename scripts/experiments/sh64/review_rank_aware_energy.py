"""Maximize effective rank over fixed degree energies.

The feasible set keeps the existing D5, D90, variance, and within-object
constraints. Only the four degree energies move. Photo features are not read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog, minimize

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from distill_target_features import score_candidate  # noqa: E402
from pilot_second_order import column, structure_report, window_vector  # noqa: E402
from review_fixed_energy_sh import (  # noqa: E402
    assemble,
    encode_renders,
    even_semantic,
    family_rates,
    load_references,
    mean_over,
    orbit_of,
    pair_table,
    retrieval,
    table_of,
)
from review_sh64_preservation import DEGREE_INDEX, semantic_matrix  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.trajectory import log_speed_jerk, window_scores  # noqa: E402
from cache_anchor_motion import motion_windows  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "sh64_fit64"
LOW_HIGH = json.loads((ROOT / "outputs" / "abo_prep" / "train_tertiles.json").read_text())["edges"]
LOW = float(LOW_HIGH["small_max"])
HIGH = float(LOW_HIGH["moderate_max"])
DIM = 768


def degree_ids() -> np.ndarray:
    ids = np.empty(DIM, dtype=np.int64)
    for degree in range(4):
        ids[DEGREE_INDEX[degree]] = degree
    return ids


def unit_matrix(coefficients: np.ndarray, semantic: np.ndarray) -> np.ndarray:
    pure = []
    for degree in range(4):
        weights = np.zeros(4)
        weights[degree] = 1.0
        base = assemble(coefficients, semantic, weights)
        pure.append(np.stack([orbit_of(vector) for vector in base]))
    stacked = np.concatenate([block.reshape(-1, DIM) for block in pure], axis=1)
    return stacked.reshape(len(coefficients), 72, 4, DIM).transpose(0, 1, 3, 2).reshape(-1, DIM, 4)


def covariance_of(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """blocks: (n, 768, 4) unit-degree coordinates in separate columns."""
    combined = blocks.sum(axis=2)
    centered = combined - combined.mean(axis=0, keepdims=True)
    covariance = (centered.T @ centered) / (combined.shape[0] - 1)
    return covariance, centered.mean(axis=0)


def batch_rank(weights: np.ndarray, covariance: np.ndarray, degree_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda")
    cov = torch.tensor(covariance, dtype=torch.float64, device=device)
    ids = torch.tensor(degree_index, dtype=torch.long, device=device)
    found_rank = []
    found_variance = []
    tensor = torch.tensor(weights, dtype=torch.float64, device=device)
    for start in range(0, len(tensor), 32):
        chunk = tensor[start : start + 32]
        scale = torch.sqrt(chunk[:, ids])
        sigma = scale[:, :, None] * cov * scale[:, None, :]
        sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
        values = torch.linalg.eigvalsh(sigma).clamp(min=0.0)
        largest = values[:, -1]
        keep = values >= (1e-8 * largest)[:, None]
        values = torch.where(keep, values, torch.zeros_like(values))
        total = values.sum(dim=-1)
        safe = total > 0
        probabilities = torch.zeros_like(values)
        probabilities[safe] = values[safe] / total[safe, None]
        logp = torch.zeros_like(probabilities)
        positive = probabilities > 0
        logp[positive] = torch.log(probabilities[positive])
        entropy = -(probabilities * logp).sum(dim=-1)
        rank = torch.exp(entropy) / DIM
        rank = torch.where(safe, rank, torch.zeros_like(rank))
        variance = total / DIM
        found_rank.append(rank.detach().cpu().numpy())
        found_variance.append(variance.detach().cpu().numpy())
    return np.concatenate(found_rank), np.concatenate(found_variance)


def feasible_mask(weights: np.ndarray, d5, d90, within, traces, cap, low, high, floor, variance_floor) -> np.ndarray:
    predicted_d5 = weights @ d5
    predicted_d90 = weights @ d90
    predicted_within = weights @ within
    predicted_variance = weights @ traces
    return (
        (predicted_d5 <= cap + 1e-12)
        & (predicted_d90 >= low - 1e-12)
        & (predicted_d90 <= high + 1e-12)
        & (predicted_within >= floor - 1e-12)
        & (predicted_variance >= variance_floor - 1e-12)
    )


def polish(start: np.ndarray, covariance, degree_index, d5, d90, within, traces, cap, low, high, floor, variance_floor) -> dict:
    def objective(values):
        rank, _ = batch_rank(values.reshape(1, 4), covariance, degree_index)
        return -float(rank[0])

    constraints = [
        {"type": "eq", "fun": lambda values: np.sum(values) - 1.0},
        {"type": "ineq", "fun": lambda values: cap - float(values @ d5)},
        {"type": "ineq", "fun": lambda values: float(values @ d90) - low},
        {"type": "ineq", "fun": lambda values: high - float(values @ d90)},
        {"type": "ineq", "fun": lambda values: float(values @ within) - floor},
        {"type": "ineq", "fun": lambda values: float(values @ traces) - variance_floor},
    ]
    result = minimize(
        objective,
        start,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 4,
        constraints=constraints,
        options={"maxiter": 30, "ftol": 1e-10, "disp": False},
    )
    weights = np.clip(result.x, 0.0, None)
    weights = weights / weights.sum()
    rank, variance = batch_rank(weights.reshape(1, 4), covariance, degree_index)
    return {"weights": weights, "rank": float(rank[0]), "variance": float(variance[0]), "success": bool(result.success)}


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main() -> None:
    rows, coefficients, even, odd, images, masks = load_references()
    frozen, proposed = encode_renders(rows, images)
    frozen /= np.linalg.norm(frozen, axis=-1, keepdims=True)
    proposed /= np.linalg.norm(proposed, axis=-1, keepdims=True)
    pairs = {row["spin_id"]: pair_table(rgb, mask) for row, rgb, mask in zip(rows, images, masks)}
    windows = []
    for row in rows:
        windows.extend(motion_windows(row, pairs[row["spin_id"]], LOW, HIGH))
    frozen_table = table_of(frozen, rows)
    proposed_table = table_of(proposed, rows)
    frozen_structure = structure_report(frozen_table, rows, pairs, LOW, HIGH)
    proposed_structure = structure_report(proposed_table, rows, pairs, LOW, HIGH)
    distance_families = [index for index, row in enumerate(rows) if row["family"] in frozen_structure["distances"]]
    semantic = even_semantic(frozen, semantic_matrix())
    rates = family_rates(coefficients, semantic)
    d5 = mean_over(rates, distance_families, "d5")
    d90 = mean_over(rates, distance_families, "d90")
    within = mean_over(rates, list(range(len(rows))), "within")
    frozen_rank = frozen_structure["rank"]["normalized_effective_rank"]
    frozen_variance = frozen_structure["rank"]["mean_variance"]
    cap = 0.95 * float(np.mean(list(column(frozen_structure["distances"], "d5").values())))
    low = 0.90 * float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    high = 1.10 * float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    floor = 0.90 * float(np.mean(list(proposed_structure["within_family_variance"].values())))
    variance_floor = 0.90 * frozen_variance
    blocks = []
    for degree in range(4):
        weights = np.zeros(4)
        weights[degree] = 1.0
        base = assemble(coefficients, semantic, weights)
        orbits = np.stack([orbit_of(vector) for vector in base])
        blocks.append(orbits.reshape(-1, DIM))
    combined = np.stack(blocks, axis=2)
    covariance = np.zeros((DIM, DIM), dtype=np.float64)
    centered = combined.sum(axis=2)
    centered -= centered.mean(axis=0, keepdims=True)
    covariance = (centered.T @ centered) / (centered.shape[0] - 1)
    traces = np.array([float(np.trace(covariance[np.ix_(DEGREE_INDEX[degree], DEGREE_INDEX[degree])])) / DIM for degree in range(4)])
    degree_index = degree_ids()
    reference = np.array([0.43700367434009124, 0.5629963256599089, 0.0, 0.0])
    reference_rank, reference_variance = batch_rank(reference.reshape(1, 4), covariance, degree_index)
    reference_features = np.stack([orbit_of(vector) for vector in assemble(coefficients, semantic, reference)]).reshape(-1, DIM)
    reference_stats = collapse_stats(reference_features)
    divisions = 100
    grid = []
    for first in range(divisions + 1):
        for second in range(divisions - first + 1):
            for third in range(divisions - first - second + 1):
                fourth = divisions - first - second - third
                grid.append((first, second, third, fourth))
    grid = np.asarray(grid, dtype=np.float64) / divisions
    # Cover points slightly outside the polytope so every feasible weight has a sampled neighbor.
    slack = 1.0 / divisions
    relaxed = feasible_mask(
        grid,
        d5,
        d90,
        within,
        traces,
        cap + slack * float(np.sum(np.abs(d5))),
        low - slack * float(np.sum(np.abs(d90))),
        high + slack * float(np.sum(np.abs(d90))),
        floor - slack * float(np.sum(np.abs(within))),
        variance_floor - slack * float(np.sum(np.abs(traces))),
    )
    candidates = grid[relaxed]
    print(f"grid {len(grid)} relaxed {len(candidates)}", flush=True)
    ranks, variances = batch_rank(candidates, covariance, degree_index)
    exact = feasible_mask(candidates, d5, d90, within, traces, cap, low, high, floor, variance_floor)
    # Variance in the mask used the trace. Replace it with the clipped scorer variance.
    exact = exact & (variances >= variance_floor - 1e-12)
    print(f"exact feasible {int(exact.sum())} best grid {float(ranks[exact].max()) if exact.any() else None}", flush=True)
    if not exact.any():
        report = {"decision": "stop", "reason": "no energy share meets D5, D90, variance, and within together", "frozen_rank": frozen_rank}
        (OUT / "rank_aware_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable(report), indent=2), flush=True)
        return
    order = np.argsort(-np.where(exact, ranks, -np.inf))
    starts = [candidates[index] for index in order[:3]]
    polished = []
    for start in starts:
        found = polish(start, covariance, degree_index, d5, d90, within, traces, cap, low, high, floor, variance_floor)
        keep, found_variance = batch_rank(found["weights"].reshape(1, 4), covariance, degree_index)
        found["rank"] = float(keep[0])
        found["variance"] = float(found_variance[0])
        found["feasible"] = bool(feasible_mask(found["weights"].reshape(1, 4), d5, d90, within, traces, cap, low, high, floor, variance_floor)[0] and found["variance"] >= variance_floor - 1e-9)
        polished.append(found)
        print({"weights": found["weights"].tolist(), "rank": found["rank"], "feasible": found["feasible"]}, flush=True)
    feasible_polished = [item for item in polished if item["feasible"]]
    if not feasible_polished:
        report = {"decision": "stop", "reason": "no feasible polished candidate", "frozen_rank": frozen_rank}
        (OUT / "rank_aware_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable(report), indent=2), flush=True)
        return
    best = max(feasible_polished, key=lambda item: item["rank"])
    weights = best["weights"]
    mixed = assemble(coefficients, semantic, weights)
    orbits = np.stack([orbit_of(vector) for vector in mixed])
    stats = collapse_stats(orbits.reshape(-1, DIM))
    rank_ratio = float(stats["normalized_effective_rank"] / frozen_rank)
    variance_ratio = float(stats["mean_variance"] / frozen_variance)
    scored_constraints = {
        "d5": float(d5 @ weights),
        "d90": float(d90 @ weights),
        "within": float(within @ weights),
        "variance": float(stats["mean_variance"]),
        "rank": float(stats["normalized_effective_rank"]),
        "rank_ratio": rank_ratio,
        "variance_ratio": variance_ratio,
    }
    midpoint = 0.5 * (weights + starts[0])
    midpoint = midpoint / midpoint.sum()
    midpoint_rank, _ = batch_rank(np.stack([weights, starts[0], midpoint]), covariance, degree_index)
    concave_violation = float(midpoint_rank[2] - 0.5 * (midpoint_rank[0] + midpoint_rank[1]))
    report = {
        "feature_source": "saved render RGB cache, not photo features",
        "windows": len(windows),
        "rank_definition": "exp(Shannon entropy of clipped covariance eigenvalues) / 768",
        "frozen_rank": frozen_rank,
        "frozen_variance": frozen_variance,
        "targets": {"d5_cap": cap, "d90_low": low, "d90_high": high, "within_floor": floor, "variance_floor": variance_floor},
        "reference_match": {
            "fast_rank": float(reference_rank[0]),
            "collapse_rank": float(reference_stats["normalized_effective_rank"]),
            "abs_diff": abs(float(reference_rank[0]) - float(reference_stats["normalized_effective_rank"])),
        },
        "grid": {"divisions": divisions, "evaluated": int(len(candidates)), "feasible": int(exact.sum()), "best_rank": float(ranks[exact].max())},
        "concavity_gap": concave_violation,
        "polished": [{key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in item.items()} for item in polished],
        "weights": weights.tolist(),
        "scored_constraints": scored_constraints,
        "global_limit": "Spectral entropy of A(w) C A(w) is continuous on the simplex but not concave, and it is not Lipschitz at a zero energy because cross-degree blocks scale with sqrt(w). No closed form. The reported weights are the best stationary point among local ascents from the top of a complete 1/100 barycentric grid.",
    }
    spins = [row["spin_id"] for row in rows]
    base = score_candidate(proposed_table, orbits, frozen_table, rows, pairs, LOW, HIGH, windows, spins)
    candidate_table = table_of(orbits, rows)
    common = 0
    coarse_target = {}
    coarse_proposed = {}
    for window in windows:
        target_score = window_scores(window_vector(candidate_table, window))
        proposed_score = window_scores(window_vector(proposed_table, window))
        frozen_score = window_scores(window_vector(frozen_table, window))
        jerk = log_speed_jerk(window_vector(candidate_table, window))
        if None in (target_score, proposed_score, frozen_score, jerk):
            continue
        common += 1
        coarse_target.setdefault(window["family"], []).append(target_score["alpha_coarse"])
        coarse_proposed.setdefault(window["family"], []).append(proposed_score["alpha_coarse"])
    family_target = {family: float(np.mean(values)) for family, values in coarse_target.items()}
    family_proposed = {family: float(np.mean(values)) for family, values in coarse_proposed.items()}
    turning = {
        "families": len(family_target),
        "target_mean": float(np.mean(list(family_target.values()))),
        "proposed_mean": float(np.mean(list(family_proposed.values()))),
        "target_p90": float(np.quantile(list(family_target.values()), 0.9)),
        "proposed_p90": float(np.quantile(list(family_proposed.values()), 0.9)),
    }
    turning["passed"] = bool(turning["target_mean"] <= turning["proposed_mean"] + 2.0 and turning["target_p90"] <= turning["proposed_p90"] + 2.0)
    target_d5 = float(np.mean(list(column(structure_report(candidate_table, rows, pairs, LOW, HIGH)["distances"], "d5").values())))
    frozen_d5 = float(np.mean(list(column(frozen_structure["distances"], "d5").values())))
    d5_versus_frozen = {"target": target_d5, "frozen": frozen_d5, "ratio": target_d5 / frozen_d5, "passed": bool(target_d5 <= 0.95 * frozen_d5)}
    geometry_pass = bool(base["passed"] and d5_versus_frozen["passed"] and turning["passed"] and common == len(windows))
    report.update({"base": base, "turning": turning, "d5_versus_frozen": d5_versus_frozen, "windows_common": common, "geometry_pass": geometry_pass})
    if not geometry_pass:
        report["decision"] = "stop"
        report["retrieval_ran"] = False
        (OUT / "rank_aware_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable({"decision": "stop", "weights": weights.tolist(), "rank_ratio": rank_ratio, "preservation": base["preservation"], "d5_upper": base["d5"]["upper95_one_sided"], "p95_upper": base["p95"]["upper95_one_sided"], "turning": turning["passed"]}), indent=2), flush=True)
        return
    found = retrieval(rows, even, odd, weights, proposed, frozen)
    report["retrieval_ran"] = True
    report["retrieval"] = found
    report["decision"] = "pass" if found["passed"] else "stop"
    (OUT / "rank_aware_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
    print(json.dumps(jsonable({"decision": report["decision"], "retrieval": found}), indent=2), flush=True)


if __name__ == "__main__":
    main()
