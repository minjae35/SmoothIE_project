"""Zero-render check of the SH target identities against the existing scorer.

This does not render, train, or change the metric functions. A constant orbit
whose chords fall below the scorer floor stays missing rather than becoming 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.special as special

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.metrics.trajectory import log_speed_jerk, window_scores  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "sh64_precheck"
H = np.deg2rad(5.0)
DEGREE = 3


def complex_sh(degree: int, order: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return special.sph_harm_y(degree, order, theta, phi)


def real_sh(degree: int, order: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Orthonormal real SH with the Condon-Shortley phase."""
    if order == 0:
        return np.real(complex_sh(degree, 0, theta, phi))
    sign = -1.0 if order % 2 else 1.0
    if order > 0:
        return np.sqrt(2.0) * sign * np.real(complex_sh(degree, order, theta, phi))
    return np.sqrt(2.0) * sign * np.imag(complex_sh(degree, -order, theta, phi))


def basis_index() -> list[tuple[int, int]]:
    return [(degree, order) for degree in range(DEGREE + 1) for order in range(-degree, degree + 1)]


def evaluate_basis(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    columns = [real_sh(degree, order, theta, phi) for degree, order in basis_index()]
    return np.stack(columns, axis=-1)


def orthonormality() -> dict:
    nodes, weights = special.roots_legendre(24)
    theta = np.arccos(nodes)
    phi = (np.arange(48) + 0.5) * (2.0 * np.pi / 48.0)
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    values = evaluate_basis(theta_grid, phi_grid)
    flat_weights = np.repeat(weights, 48) * (2.0 * np.pi / 48.0)
    matrix = values.reshape(-1, values.shape[-1])
    gram = (matrix * flat_weights[:, None]).T @ matrix
    error = gram - np.eye(gram.shape[0])
    return {"max_abs_error": float(np.max(np.abs(error))), "basis": len(basis_index())}


def coefficients_of(points: np.ndarray, weights: np.ndarray, colors: np.ndarray) -> np.ndarray:
    radius = np.linalg.norm(points, axis=1)
    theta = np.arccos(np.clip(points[:, 2] / radius, -1.0, 1.0))
    phi = np.arctan2(points[:, 1], points[:, 0]) % (2.0 * np.pi)
    basis = evaluate_basis(theta, phi)
    blocks = []
    for channel in range(colors.shape[1]):
        blocks.append((weights * colors[:, channel]) @ basis)
    return np.concatenate(blocks)


def rotate_z(points: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    rotated = points.copy()
    rotated[:, 0] = cosine * points[:, 0] - sine * points[:, 1]
    rotated[:, 1] = sine * points[:, 0] + cosine * points[:, 1]
    return rotated


def rotate_coefficients(coeffs: np.ndarray, angle: float) -> np.ndarray:
    """Match a positive azimuth rotation of the points.

    With this real basis, increasing point azimuth by ``angle`` multiplies
    complex order ``m`` by ``exp(-i m angle)``. The plane rotation below uses
    that sign. ``cos(mu)`` itself does not depend on it.
    """
    angle = -angle
    output = coeffs.copy()
    width = (DEGREE + 1) ** 2
    names = basis_index()
    for block in range(coeffs.size // width):
        base = block * width
        for degree in range(DEGREE + 1):
            for order in range(1, degree + 1):
                cosine, sine = np.cos(order * angle), np.sin(order * angle)
                positive = names.index((degree, order))
                negative = names.index((degree, -order))
                left = output[base + positive]
                right = output[base + negative]
                output[base + positive] = cosine * left + sine * right
                output[base + negative] = -sine * left + cosine * right
    return output


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def rotation_agreement() -> dict:
    rng = np.random.default_rng(0)
    points = rng.normal(size=(12, 3))
    points[:, 2] += 0.4
    weights = rng.uniform(0.2, 1.0, size=12)
    colors = rng.uniform(0.0, 1.0, size=(12, 2))
    original = coefficients_of(points, weights, colors)
    rows = []
    for degrees in (5.0, 37.0, -18.0):
        angle = np.deg2rad(degrees)
        direct = coefficients_of(rotate_z(points, angle), weights, colors)
        rotated = rotate_coefficients(original, angle)
        raw = float(np.linalg.norm(direct - rotated))
        normalized = float(np.linalg.norm(unit(direct) - unit(rotated)))
        rows.append({"degrees": degrees, "raw_l2": raw, "unit_l2": normalized})
    return {"examples": rows, "max_unit_l2": max(row["unit_l2"] for row in rows)}


def orbit(weights: dict[int, float], count: int = 72) -> np.ndarray:
    frames = []
    for index in range(count):
        angle = index * H
        values = [np.sqrt(weights.get(0, 0.0))]
        for order in (1, 2, 3):
            amplitude = np.sqrt(weights.get(order, 0.0))
            values.extend([amplitude * np.cos(order * angle), amplitude * np.sin(order * angle)])
        frames.append(values)
    return np.asarray(frames, dtype=np.float64)


def score_orbit(weights: dict[int, float]) -> dict:
    points = orbit(weights)
    window = points[10:15]
    direction = window_scores(window)
    jerk = log_speed_jerk(window)
    dots = np.sum(points * np.roll(points, -1, axis=0), axis=1)
    distances = 1.0 - dots
    return {
        "weights": weights,
        "d5_mean": float(distances.mean()),
        "d5_std": float(distances.std()),
        "alpha_h": None if direction is None else direction["alpha_h"],
        "alpha_coarse": None if direction is None else direction["alpha_coarse"],
        "excess": None if direction is None else direction["excess"],
        "jerk": jerk,
        "defined": direction is not None and jerk is not None,
    }


def analytic_d(weights: dict[int, float], steps: int) -> float:
    angle = steps * H
    return float(sum(weight * (1.0 - np.cos(order * angle)) for order, weight in weights.items()))


def turning_cosine(weights: dict[int, float], steps: int) -> float:
    angle = steps * H
    numerator = sum(weight * (1.0 - np.cos(order * angle)) * np.cos(order * angle) for order, weight in weights.items())
    denominator = sum(weight * (1.0 - np.cos(order * angle)) for order, weight in weights.items())
    return float(numerator / denominator)


def excess_upper_bound() -> dict:
    x1 = float(np.cos(H))
    x3 = float(np.cos(3.0 * H))

    def value(alpha: float) -> float:
        line = ((alpha - x3) * ((1.0 + x1) * (2.0 * x1 * x1 - 1.0)) + (x1 - alpha) * ((1.0 + x3) * (2.0 * x3 * x3 - 1.0))) / (x1 - x3)
        cosine = min(1.0, max(-1.0, line / (1.0 + alpha)))
        return float(np.rad2deg(np.arccos(alpha) - 0.5 * np.arccos(cosine)))

    grid = np.linspace(x3, x1, 200001)
    evaluated = np.array([value(alpha) for alpha in grid])
    best = int(np.argmax(evaluated))
    return {"a": float(grid[best]), "excess_deg": float(evaluated[best]), "specified_excess_deg": 0.0719218, "specified_a": 0.98439975}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ortho = orthonormality()
    rotation = rotation_agreement()
    pure = {}
    for order in (1, 2, 3):
        weights = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, order: 1.0}
        scored = score_orbit(weights)
        scored["analytic_d5"] = analytic_d(weights, 1)
        scored["analytic_alpha_h"] = float(np.rad2deg(np.arccos(np.clip(turning_cosine(weights, 1), -1.0, 1.0))))
        scored["analytic_alpha_coarse"] = float(np.rad2deg(np.arccos(np.clip(turning_cosine(weights, 2), -1.0, 1.0))))
        pure[str(order)] = scored
    axis = score_orbit({0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0})
    moving = 1e-4
    near = score_orbit({0: 1.0 - moving, 1: 0.0, 2: 0.0, 3: moving})
    below = score_orbit({0: 1.0 - 1e-16, 1: 0.0, 2: 0.0, 3: 1e-16})
    bound = excess_upper_bound()
    target_a = bound["a"]
    x1, x3 = float(np.cos(H)), float(np.cos(3.0 * H))
    # Recover the m=1,3 mixture whose chord-weighted mean cosine is the maximizing a.
    ratio = (target_a - x3) / (x1 - target_a)
    one = float(np.cos(H))
    three = float(np.cos(3.0 * H))
    weight1 = ratio * (1.0 - three) / ((1.0 - one) + ratio * (1.0 - three))
    mixture_weights = {0: 0.0, 1: weight1, 2: 0.0, 3: 1.0 - weight1}
    mixture = score_orbit(mixture_weights)
    mixture["analytic_excess"] = float(
        np.rad2deg(np.arccos(np.clip(turning_cosine(mixture_weights, 1), -1.0, 1.0)))
        - 0.5 * np.rad2deg(np.arccos(np.clip(turning_cosine(mixture_weights, 2), -1.0, 1.0)))
    )
    m3 = pure["3"]
    checks = {
        "orthonormal_max_abs": ortho["max_abs_error"] <= 1e-8,
        "rotation_unit_l2": rotation["max_unit_l2"] <= 1e-8,
        "m3_d5": abs(m3["d5_mean"] - (1.0 - np.cos(np.deg2rad(15.0)))) <= 1e-10 and m3["d5_std"] <= 1e-12,
        "m3_turning": abs(m3["alpha_h"] - 15.0) <= 1e-6 and abs(m3["alpha_coarse"] - 30.0) <= 1e-6,
        "m3_excess_jerk": abs(m3["excess"]) <= 1e-8 and abs(m3["jerk"]) <= 1e-10,
        "single_frequency_excess_zero": all(abs(pure[str(order)]["excess"]) <= 1e-8 for order in (1, 2, 3)),
        "axisymmetric_undefined": not axis["defined"],
        "tiny_motion_undefined": not below["defined"],
        "near_axis_defined_and_not_filled": near["defined"] and near["jerk"] is not None and abs(near["jerk"]) <= 1e-8,
        "excess_bound": abs(bound["excess_deg"] - 0.0719218) <= 1e-4,
        "mixture_matches_scorer": abs(mixture["excess"] - max(0.0, mixture["analytic_excess"])) <= 1e-6,
    }
    payload = {
        "rendered": False,
        "metric_modified": False,
        "sh": "real orthonormal Condon-Shortley, degrees 0-3, scipy sph_harm_y",
        "orthonormality": ortho,
        "rotation": rotation,
        "pure_frequency": pure,
        "axisymmetric": axis,
        "near_axisymmetric": near,
        "below_scorer_floor": below,
        "excess_upper_bound": bound,
        "maximum_mixture": mixture,
        "checks": checks,
        "math_passed": all(checks.values()),
    }
    (OUT / "math_check.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"math_passed": payload["math_passed"], "checks": checks, "rotation": rotation["max_unit_l2"], "excess_bound": bound}, indent=2))


if __name__ == "__main__":
    main()
