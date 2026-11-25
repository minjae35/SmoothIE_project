"""Blocked order-2 Fourier on the cached Proposed CLS sequences.

Same fit as the saved azimuth low-pass check: order 2, 24-azimuth blocks,
absolute azimuth. No order search and no new encoding. The confirmation
families are not in this cache and are not scored.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table, paired_interval  # noqa: E402
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import (  # noqa: E402
    TERTILES,
    collect_windows,
    column,
    ratio_upper,
    structure_report,
    window_vector,
)
from smoothie.metrics.trajectory import log_speed_jerk, window_scores  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "metric_validity"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
ORDER = 2
BLOCK = 24
TAU_FINE = 0.06416342566235317
TAU_COARSE = 0.09362282450225264


def design(theta: np.ndarray, order: int = ORDER) -> np.ndarray:
    columns = [np.ones(len(theta))]
    for harmonic in range(1, order + 1):
        columns.append(np.sin(harmonic * theta))
        columns.append(np.cos(harmonic * theta))
    return np.stack(columns, axis=1)


def true_theta(azimuths: np.ndarray) -> np.ndarray:
    return azimuths.astype(np.float64) * 5.0 * np.pi / 180.0


def blocked_fourier(features: np.ndarray) -> tuple[np.ndarray, dict]:
    """Predict every azimuth from the other two 24-view blocks, then L2-normalize."""
    azimuths = np.arange(72)
    theta = true_theta(azimuths)
    raw = np.zeros_like(features)
    identified = []
    for start in (0, 24, 48):
        query = np.arange(start, start + BLOCK)
        fit = np.array([azimuth for azimuth in azimuths if azimuth < start or azimuth >= start + BLOCK])
        predictors = design(theta[fit])
        coefficient, _, rank, _ = np.linalg.lstsq(predictors, features[fit], rcond=None)
        raw[query] = design(theta[query]) @ coefficient
        identified.append(bool(len(fit) >= predictors.shape[1] and rank >= predictors.shape[1]))
    norms = np.linalg.norm(raw, axis=1)
    unit = raw / np.maximum(norms[:, None], 1e-12)
    return unit, {"identified": all(identified), "prenorm_mean": float(np.mean(norms)), "prenorm_min": float(np.min(norms))}


def interior(window: dict) -> bool:
    slots = [int(slot) % 72 for slot in window["slots"][:5]]
    return len({slot // BLOCK for slot in slots}) == 1


def family_scores(reference: dict, candidate: dict, windows: list[dict], keep) -> dict[str, dict[str, float]]:
    grouped = defaultdict(list)
    for window in windows:
        if not keep(window):
            continue
        try:
            proposed = window_scores(window_vector(reference, window))
            current = window_scores(window_vector(candidate, window))
        except KeyError:
            continue
        jerk = log_speed_jerk(window_vector(candidate, window))
        if proposed is None or current is None or jerk is None:
            continue
        paired = max(0.0, current["alpha_h"] - proposed["alpha_coarse"] / 2.0)
        below = min(current["fine_left_norm"], current["fine_right_norm"]) < TAU_FINE or min(current["coarse_left_norm"], current["coarse_right_norm"]) < TAU_COARSE
        grouped[window["family"]].append((current["excess"], paired, jerk, below))
    scored = {}
    for family, rows in grouped.items():
        scored[family] = {
            "excess": float(np.mean([row[0] for row in rows])),
            "paired": float(np.mean([row[1] for row in rows])),
            "jerk": float(np.mean([row[2] for row in rows])),
            "below_tau": float(np.mean([row[3] for row in rows])),
            "n": len(rows),
        }
    return scored


def contrast(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    paired = paired_interval(reference, candidate)
    keys = sorted(set(reference) & set(candidate))
    baseline = float(np.mean([reference[key] for key in keys]))
    return {
        "relative": -paired["point"] / baseline,
        "absolute": paired["point"],
        "ci95": paired["ci95"],
        "upper95_one_sided": paired["upper95_one_sided"],
        "families": paired["units"],
        "passes_10": bool(-paired["point"] / baseline >= 0.10 and paired["ci95"][1] < 0),
    }


def main() -> None:
    confirmation = set(json.loads((OUT / "protocol.json").read_text())["protocol"]["confirmation_split"]["families"])
    partitions = choose_families()
    if set(partitions["internal_dev"]) & confirmation:
        raise RuntimeError("internal-dev overlaps the confirmation split")
    rows = family_rows(partitions["internal_dev"])
    proposed = load_proposed()
    spins = {row["spin_id"] for row in rows}
    if spins & {family for family in confirmation}:
        raise RuntimeError("a confirmation family is in the feature cache")
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(spins)
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(windows)}")
    by_spin = defaultdict(dict)
    for (spin, azimuth), vector in proposed.items():
        if spin in spins:
            by_spin[spin][azimuth] = vector
    fourier = {}
    prenorms = []
    for row in rows:
        stacked = np.stack([by_spin[row["spin_id"]][azimuth] for azimuth in range(72)])
        unit, info = blocked_fourier(stacked)
        if not info["identified"] or info["prenorm_min"] <= 1e-8:
            raise RuntimeError(f"{row['spin_id']} Fourier fit is not identified")
        prenorms.append(info["prenorm_mean"])
        for azimuth in range(72):
            fourier[(row["spin_id"], azimuth)] = unit[azimuth]
    payload = np.load(CACHE, allow_pickle=True)
    frozen = {(str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64) for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"]) if str(spin) in spins}
    proposed_structure = structure_report(proposed, rows, pairs, low, high)
    fourier_structure = structure_report(fourier, rows, pairs, low, high)
    frozen_structure = structure_report(frozen, rows, pairs, low, high)
    full = family_scores(proposed, fourier, windows, lambda _window: True)
    inside = family_scores(proposed, fourier, windows, interior)
    proposed_full = family_scores(proposed, proposed, windows, lambda _window: True)
    def col(scored, key):
        return {family: values[key] for family, values in scored.items()}
    frozen_rank = frozen_structure["rank"]["normalized_effective_rank"]
    frozen_var = frozen_structure["rank"]["mean_variance"]
    frozen_d90 = float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    fourier_d90 = float(np.mean([row["d90"] for row in fourier_structure["distances"].values()]))
    within_ratio = float(np.mean(list(fourier_structure["within_family_variance"].values()))) / float(np.mean(list(proposed_structure["within_family_variance"].values())))
    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(fourier_structure["distances"], "d5"))
    preservation = {
        "rank_ratio": fourier_structure["rank"]["normalized_effective_rank"] / frozen_rank,
        "variance_ratio": fourier_structure["rank"]["mean_variance"] / frozen_var,
        "d90_ratio": fourier_d90 / frozen_d90,
        "within_ratio": within_ratio,
    }
    preservation["passed"] = bool(
        preservation["rank_ratio"] >= 0.90
        and preservation["variance_ratio"] >= 0.90
        and 0.90 <= preservation["d90_ratio"] <= 1.10
        and preservation["within_ratio"] >= 0.90
    )
    direction = {
        "excess": contrast(col(proposed_full, "excess"), col(full, "excess")),
        "paired": contrast(col(proposed_full, "paired"), col(full, "paired")),
        "jerk": contrast(col(proposed_full, "jerk"), col(full, "jerk")),
    }
    report = {
        "method": "blocked Fourier order 2, absolute azimuth, 24-view blocks",
        "offline": True,
        "sees_240_degrees_of_the_same_spin": True,
        "trained": False,
        "cache": "Proposed CLS on the 64 internal-dev train spins",
        "confirmation_families_scored": False,
        "windows": {"locked": len(windows), "interior": sum(interior(window) for window in windows), "cross_block": sum(not interior(window) for window in windows)},
        "prenorm_mean": float(np.mean(prenorms)),
        "below_tau_fraction": float(np.mean([row["below_tau"] for row in full.values()])),
        "distances": {
            "proposed_d5": float(np.mean([row["d5"] for row in proposed_structure["distances"].values()])),
            "fourier_d5": float(np.mean([row["d5"] for row in fourier_structure["distances"].values()])),
            "d5_ratio": d5,
            "fourier_d90": fourier_d90,
            "frozen_d90": frozen_d90,
        },
        "direction_on_locked_windows": direction,
        "interior_windows_only": {
            "excess": contrast(col(family_scores(proposed, proposed, windows, interior), "excess"), col(inside, "excess")),
            "jerk": contrast(col(family_scores(proposed, proposed, windows, interior), "jerk"), col(inside, "jerk")),
        },
        "preservation": preservation,
        "a_passes": bool(d5["upper95_one_sided"] <= 1.02),
        "direction_passes": bool(direction["excess"]["passes_10"] and direction["paired"]["passes_10"]),
        "abruptness_passes": bool(direction["jerk"]["passes_10"]),
    }
    report["protocol_geometry_passes"] = bool(report["a_passes"] and report["direction_passes"] and report["abruptness_passes"] and preservation["passed"])
    (OUT / "fourier_proposed.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ("windows", "prenorm_mean", "below_tau_fraction", "distances", "direction_on_locked_windows", "preservation", "protocol_geometry_passes")}, indent=2))


if __name__ == "__main__":
    main()
