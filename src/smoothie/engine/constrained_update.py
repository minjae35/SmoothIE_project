"""Post-update feasibility backtracking for Proposed-preserving updates.

This is not a soft hinge penalty. The objective may be any scalar loss; A and
information-preservation checks are hard constraints evaluated after a real
parameter step. A violating step is shrunk or fully restored together with the
optimizer state. Gradient projection alone is never treated as a guarantee.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch


ALPHAS = (1.0, 0.5, 0.25, 0.125, 0.0625)


@dataclass
class ConstraintReport:
    passed: bool
    reasons: list[str]
    metrics: dict[str, float]


def clone_trainable(model) -> dict[str, torch.Tensor]:
    return model.trainable_state()


def restore_trainable(model, state: dict[str, torch.Tensor]) -> None:
    model.load_trainable(state)


def clone_optimizer(optimizer: torch.optim.Optimizer) -> dict:
    return copy.deepcopy(optimizer.state_dict())


def restore_optimizer(optimizer: torch.optim.Optimizer, state: dict) -> None:
    optimizer.load_state_dict(state)


def scale_grads(parameters, alpha: float) -> None:
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(alpha)


def dual_batch_ok(before: dict[str, float], after: dict[str, float], slack: float = 1e-6) -> bool:
    """Require joint non-increase of direction and speed on the same batch."""
    return after["direction"] <= before["direction"] + slack and after["speed"] <= before["speed"] + slack


def relative_pair_progress(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    direction = 0.0 if before["direction"] <= 1e-12 else (before["direction"] - after["direction"]) / before["direction"]
    speed = 0.0 if before["speed"] <= 1e-12 else (before["speed"] - after["speed"]) / before["speed"]
    return {
        "direction_rel": float(direction),
        "speed_rel": float(speed),
        "balanced": float(min(direction, speed)),
        "one_sided": float(abs(direction - speed)),
    }


def mean_unit(features: np.ndarray) -> np.ndarray:
    vector = np.asarray(features, dtype=np.float64).mean(axis=0)
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-12)


def family_means(table: dict, rows: list[dict]) -> dict[str, np.ndarray]:
    means = {}
    for row in rows:
        vectors = [np.asarray(table[(row["spin_id"], azimuth)], dtype=np.float64) for azimuth in range(72) if (row["spin_id"], azimuth) in table]
        if not vectors:
            continue
        means[row["family"]] = mean_unit(np.stack(vectors))
    return means


def cross_family_cosine(means: dict[str, np.ndarray]) -> float:
    names = sorted(means)
    if len(names) < 2:
        return 0.0
    values = []
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            values.append(float(np.dot(means[left], means[right])))
    return float(np.mean(values))


def anchor_drift(candidate: dict, reference: dict, keys: list[tuple[str, int]]) -> float:
    if not keys:
        return 0.0
    drifts = []
    for key in keys:
        left = np.asarray(candidate[key], dtype=np.float64)
        right = np.asarray(reference[key], dtype=np.float64)
        drifts.append(1.0 - float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))))
    return float(np.mean(drifts))


def chord_scale_ratio(candidate_windows: list[dict], reference_windows: list[dict]) -> float:
    if not candidate_windows or not reference_windows:
        return 1.0
    candidate = float(np.mean([0.5 * (row["fine_left_norm"] + row["fine_right_norm"]) for row in candidate_windows]))
    reference = float(np.mean([0.5 * (row["fine_left_norm"] + row["fine_right_norm"]) for row in reference_windows]))
    if reference <= 1e-12:
        return 1.0
    return candidate / reference


def evaluate_constraints(
    *,
    d5_ratio: float,
    p95_ratio: float,
    rank_ratio: float,
    variance_ratio: float,
    d90_ratio: float,
    within_ratio: float,
    anchor_mean: float,
    cross_delta: float,
    chord_ratio: float,
    miss_increase: float,
    d5_limit: float = 1.02,
    p95_limit: float = 1.02,
    rank_floor: float = 0.90,
    variance_floor: float = 0.90,
    d90_low: float = 0.90,
    d90_high: float = 1.10,
    within_floor: float = 0.90,
    anchor_limit: float = 0.01,
    cross_limit: float = 0.02,
    chord_low: float = 0.85,
    chord_high: float = 1.15,
    miss_limit: float = 0.02,
) -> ConstraintReport:
    metrics = {
        "d5_ratio": float(d5_ratio),
        "p95_ratio": float(p95_ratio),
        "rank_ratio": float(rank_ratio),
        "variance_ratio": float(variance_ratio),
        "d90_ratio": float(d90_ratio),
        "within_ratio": float(within_ratio),
        "anchor_mean": float(anchor_mean),
        "cross_delta": float(cross_delta),
        "chord_ratio": float(chord_ratio),
        "miss_increase": float(miss_increase),
    }
    reasons = []
    if d5_ratio > d5_limit:
        reasons.append("d5")
    if p95_ratio > p95_limit:
        reasons.append("p95")
    if rank_ratio < rank_floor:
        reasons.append("rank")
    if variance_ratio < variance_floor:
        reasons.append("variance")
    if not (d90_low <= d90_ratio <= d90_high):
        reasons.append("d90")
    if within_ratio < within_floor:
        reasons.append("within_family")
    if anchor_mean > anchor_limit:
        reasons.append("anchor_drift")
    if abs(cross_delta) > cross_limit:
        reasons.append("cross_family")
    if not (chord_low <= chord_ratio <= chord_high):
        reasons.append("chord_scale")
    if miss_increase > miss_limit:
        reasons.append("miss_rate")
    return ConstraintReport(passed=not reasons, reasons=reasons, metrics=metrics)


def constrained_step(
    *,
    model,
    optimizer: torch.optim.Optimizer,
    parameters: list[torch.nn.Parameter],
    loss: torch.Tensor,
    clip: float,
    before_terms: dict[str, float],
    evaluate_alpha,
) -> dict:
    """Take one Adam step under post-update constraints.

    ``evaluate_alpha(alpha)`` must apply the already-computed scaled update that
    is currently loaded in the model (caller restores between trials) and return
    a dict with keys ``dual_ok``, ``constraint`` (ConstraintReport), and
    ``after_terms``.
    """
    saved_weights = clone_trainable(model)
    saved_opt = clone_optimizer(optimizer)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, clip)
    base_grads = [None if parameter.grad is None else parameter.grad.detach().clone() for parameter in parameters]
    trials = []
    for alpha in ALPHAS:
        restore_trainable(model, saved_weights)
        restore_optimizer(optimizer, saved_opt)
        for parameter, grad in zip(parameters, base_grads):
            parameter.grad = None if grad is None else grad.clone()
        scale_grads(parameters, alpha)
        optimizer.step()
        result = evaluate_alpha(alpha)
        trials.append({"alpha": alpha, "dual_ok": bool(result["dual_ok"]), "constraint": result["constraint"].__dict__, "after_terms": result["after_terms"], "progress": result.get("progress")})
        if result["dual_ok"] and result["constraint"].passed:
            return {
                "accepted": True,
                "alpha": alpha,
                "before_terms": before_terms,
                "after_terms": result["after_terms"],
                "progress": result.get("progress"),
                "constraint": result["constraint"].__dict__,
                "trials": trials,
            }
    restore_trainable(model, saved_weights)
    restore_optimizer(optimizer, saved_opt)
    return {
        "accepted": False,
        "alpha": 0.0,
        "before_terms": before_terms,
        "after_terms": before_terms,
        "progress": relative_pair_progress(before_terms, before_terms),
        "constraint": trials[-1]["constraint"] if trials else None,
        "trials": trials,
    }
