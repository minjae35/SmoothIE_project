"""PCA, regularized MCCA, ridge, and the shared state kernel.

Weights are normalized to sum to 1. PCA is not whitened. MCCA is the
regularized generalized eigenproblem in the frozen spec, not a new solver.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg


class SignalAbort(RuntimeError):
    """A pre-registered signal check failed closed."""


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    if total <= 0 or not np.isfinite(total):
        raise SignalAbort("weights do not sum to a positive finite value")
    return weights / total


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = normalize_weights(weights)
    values = np.asarray(values, dtype=np.float64)
    return weights @ values if values.ndim == 1 else weights @ values


def weighted_variance(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = normalize_weights(weights)
    values = np.asarray(values, dtype=np.float64)
    mean = weighted_mean(values, weights)
    centered = values - mean
    if values.ndim == 1:
        return float(weights @ (centered ** 2))
    return weights @ (centered ** 2)


def weighted_pca(values: np.ndarray, weights: np.ndarray, n_components: int) -> dict:
    """Unwhitened PCA. Components are orthonormal columns in descending order."""
    values = np.asarray(values, dtype=np.float64)
    weights = normalize_weights(weights)
    if values.ndim != 2:
        raise ValueError("PCA expects [N, D]")
    mean = weighted_mean(values, weights)
    centered = values - mean
    covariance = centered.T @ (weights[:, None] * centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    rank = min(n_components, eigenvectors.shape[1])
    components = eigenvectors[:, :rank]
    scores = centered @ components
    return {
        "mean": mean,
        "components": components,
        "eigenvalues": eigenvalues[:rank],
        "scores": scores,
        "covariance": covariance,
    }


def regularized_mcca(
    scores: list[np.ndarray],
    weights: np.ndarray,
    n_components: int,
    ridge_trace_fraction: float = 0.01,
) -> dict:
    """Standard regularized MCCA on aligned camera scores of shape [N, d]."""
    views = [np.asarray(block, dtype=np.float64) for block in scores]
    count = len(views)
    if count < 2:
        raise SignalAbort("MCCA needs at least two cameras")
    rows, width = views[0].shape
    if any(block.shape != (rows, width) for block in views):
        raise ValueError("camera scores are not aligned")
    weights = normalize_weights(weights)
    cross = [[None for _ in range(count)] for _ in range(count)]
    for left in range(count):
        for right in range(left, count):
            block = views[left].T @ (weights[:, None] * views[right])
            cross[left][right] = block
            if right != left:
                cross[right][left] = block.T
    size = width * count
    matrix_a = np.zeros((size, size), dtype=np.float64)
    matrix_b = np.zeros((size, size), dtype=np.float64)
    for view in range(count):
        span = slice(view * width, (view + 1) * width)
        trace = float(np.trace(cross[view][view]))
        if not np.isfinite(trace) or trace == 0.0:
            raise SignalAbort("camera covariance trace is numerically 0")
        epsilon = ridge_trace_fraction * trace / width
        matrix_b[span, span] = cross[view][view] + epsilon * np.eye(width)
        for other in range(count):
            if view == other:
                continue
            other_span = slice(other * width, (other + 1) * width)
            matrix_a[span, other_span] = cross[view][other] / (count - 1)
    keep = min(n_components, size)
    eigenvalues, vectors = scipy.linalg.eigh(
        matrix_a,
        matrix_b,
        subset_by_index=[size - keep, size - 1],
    )
    eigenvalues = eigenvalues[::-1]
    vectors = vectors[:, ::-1]
    for component in range(vectors.shape[1]):
        block = vectors[:width, component]
        pivot = int(np.argmax(np.abs(block)))
        if block[pivot] < 0:
            vectors[:, component] *= -1.0
    return {
        "eigenvalues": eigenvalues,
        "vectors": vectors,
        "A": matrix_a,
        "B": matrix_b,
        "cross": cross,
        "width": width,
        "views": count,
    }


def symmetric_and_positive_definite(matrix_b: np.ndarray, atol: float = 1e-8) -> bool:
    if not np.allclose(matrix_b, matrix_b.T, atol=atol):
        return False
    eigenvalues = np.linalg.eigvalsh(matrix_b)
    return bool(np.min(eigenvalues) > 0)


def scale_directions(
    components: list[np.ndarray],
    vectors: np.ndarray,
    scores: list[np.ndarray],
    weights: np.ndarray,
    variance_floor_ratio: float = 1e-6,
) -> dict:
    """Map each camera block back to feature space and standardize by fit variance."""
    weights = normalize_weights(weights)
    width = scores[0].shape[1]
    views = len(scores)
    kept_slots = vectors.shape[1]
    projected = np.empty((views, scores[0].shape[0], kept_slots), dtype=np.float64)
    raw_directions = []
    for view in range(views):
        block = vectors[view * width : (view + 1) * width, :]
        direction = components[view] @ block
        raw_directions.append(direction)
        projected[view] = scores[view] @ block
    canonical = projected.mean(axis=0)
    variance = weighted_variance(canonical, weights)
    median = float(np.median(variance)) if variance.size else 0.0
    if median <= 0:
        keep = np.zeros(kept_slots, dtype=bool)
    else:
        keep = variance >= variance_floor_ratio * median
    scale = np.zeros(kept_slots, dtype=np.float64)
    scale[keep] = 1.0 / np.sqrt(variance[keep])
    directions = np.stack([(direction * scale)[:, keep] for direction in raw_directions], axis=0)
    return {
        "directions": directions,
        "keep": keep,
        "variance": variance,
        "scale": scale[keep],
        "projected": projected[:, :, keep] * scale[keep],
    }


def apply_directions(features: np.ndarray, mean: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """features [N, D], direction [D, K] -> [N, K]."""
    return (np.asarray(features, dtype=np.float64) - mean) @ direction


def state_codes(level_by_camera: np.ndarray, weights: np.ndarray, std_floor: float = 1e-6) -> dict:
    """level_by_camera is [V, N, K]. Returns standardized mean-over-cameras codes."""
    weights = normalize_weights(weights)
    codes = level_by_camera.mean(axis=0)
    mean = weighted_mean(codes, weights)
    variance = weighted_variance(codes, weights)
    std = np.sqrt(np.maximum(variance, 0.0))
    keep = std >= std_floor
    if not np.any(keep):
        standardized = np.zeros((codes.shape[0], 0), dtype=np.float64)
    else:
        standardized = (codes[:, keep] - mean[keep]) / std[keep]
    return {"codes": standardized, "mean": mean, "std": std, "keep": keep}


def kernel_features(codes: np.ndarray) -> np.ndarray:
    """h(s) with a constant coordinate. Rows have unit norm and the Gram is PSD."""
    codes = np.asarray(codes, dtype=np.float64)
    if codes.ndim != 2:
        raise ValueError("codes must be [N, r]")
    count, rank = codes.shape
    if rank == 0:
        raise SignalAbort("no state dimensions left for the kernel")
    features = np.empty((count, rank + 1), dtype=np.float64)
    features[:, 0] = 1.0
    features[:, 1:] = codes / np.sqrt(rank)
    denom = np.sqrt(1.0 + np.sum(codes ** 2, axis=1) / rank)
    features /= denom[:, None]
    return features


def weighted_correlation(left: np.ndarray, right: np.ndarray, weights: np.ndarray) -> float:
    weights = normalize_weights(weights)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left_center = left - float(weights @ left)
    right_center = right - float(weights @ right)
    left_scale = np.sqrt(float(weights @ (left_center ** 2)))
    right_scale = np.sqrt(float(weights @ (right_center ** 2)))
    if left_scale < 1e-12 or right_scale < 1e-12:
        return 0.0
    return float(weights @ (left_center * right_center) / (left_scale * right_scale))


def weighted_r2(target: np.ndarray, prediction: np.ndarray, weights: np.ndarray) -> float:
    weights = normalize_weights(weights)
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    center = float(weights @ target)
    total = float(weights @ ((target - center) ** 2))
    if total <= 1e-18:
        return float("nan")
    residual = float(weights @ ((target - prediction) ** 2))
    return 1.0 - residual / total


def fit_shared_ridge(
    features: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    l2: float = 0.01,
    std_floor: float = 1e-8,
) -> dict:
    """Intercept-unpenalized ridge after standardizing inputs and the target.

    The penalty is on coefficients in the standardized space, matching
    weighted mean MSE + l2 * ||b||^2.
    """
    features = np.asarray(features, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    weights = normalize_weights(weights)
    if target.ndim == 1:
        target = target[:, None]
    feature_mean = weighted_mean(features, weights)
    feature_var = weighted_variance(features, weights)
    feature_std = np.sqrt(np.maximum(feature_var, 0.0))
    keep = feature_std >= std_floor
    standardized = np.zeros_like(features)
    standardized[:, keep] = (features[:, keep] - feature_mean[keep]) / feature_std[keep]
    kept = standardized[:, keep]
    gram = kept.T @ (weights[:, None] * kept)
    system = gram + l2 * np.eye(int(keep.sum()))
    target_mean = weighted_mean(target, weights)
    target_var = weighted_variance(target, weights)
    target_std = np.sqrt(np.maximum(target_var, 0.0))
    safe = target_std >= 1e-12
    target_unit = np.zeros_like(target)
    target_unit[:, safe] = (target[:, safe] - target_mean[safe]) / target_std[safe]
    rhs = kept.T @ (weights[:, None] * target_unit)
    solved = np.linalg.solve(system, rhs)
    coefficient = np.zeros((features.shape[1], target.shape[1]), dtype=np.float64)
    coefficient[np.ix_(keep, safe)] = solved[:, safe] / feature_std[keep, None] * target_std[safe]
    intercept = target_mean - feature_mean @ coefficient
    return {
        "coefficient": coefficient,
        "intercept": intercept,
        "input_mean": feature_mean,
        "input_std": feature_std,
        "input_keep": keep,
        "target_mean": target_mean,
        "target_std": target_std,
    }


def predict_ridge(features: np.ndarray, model: dict) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    return features @ model["coefficient"] + model["intercept"]


def target_kernel(observation: np.ndarray, shared: np.ndarray, alpha: float) -> np.ndarray:
    """K* = (1-alpha) q q^T + alpha h h^T. observation and shared rows should be unit."""
    if not 0.0 <= alpha <= 0.5 + 1e-12:
        raise ValueError(f"alpha must be within the frozen cap, got {alpha}")
    kernel = (1.0 - alpha) * (observation @ observation.T) + alpha * (shared @ shared.T)
    return kernel


def squared_distance_from_gram(gram: np.ndarray) -> np.ndarray:
    return 2.0 - 2.0 * gram


def holm_mask(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=np.float64)
    count = p_values.size
    accepted = np.zeros(count, dtype=bool)
    order = np.argsort(p_values)
    still = True
    for rank, index in enumerate(order):
        threshold = alpha / (count - rank)
        if still and p_values[index] <= threshold:
            accepted[index] = True
        else:
            still = False
    return accepted


def alpha_from_calibration(min_camera_r2: np.ndarray, cap: float = 0.5) -> float:
    if min_camera_r2.size == 0:
        raise SignalAbort("no components left to set alpha")
    return float(min(cap, np.median(min_camera_r2)))
