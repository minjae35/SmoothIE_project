"""One order-2 Fourier curve for each full Proposed spin.

Every azimuth is fit and scored together. Block boundaries are not removed.
This is an in-sample description of the cached sequence, not a forecast and
not a trained model.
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

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from eval_fourier_proposed import (  # noqa: E402
    CACHE,
    OUT,
    contrast,
    design,
    family_scores,
    true_theta,
)
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows, column, ratio_upper, structure_report  # noqa: E402


def global_fourier(features: np.ndarray) -> tuple[np.ndarray, dict]:
    theta = true_theta(np.arange(72))
    predictors = design(theta)
    coefficient, _, rank, _ = np.linalg.lstsq(predictors, features, rcond=None)
    raw = predictors @ coefficient
    identified = bool(len(features) >= predictors.shape[1] and rank >= predictors.shape[1])
    norms = np.linalg.norm(raw, axis=1)
    unit = raw / np.maximum(norms[:, None], 1e-12)
    return unit, {"identified": identified, "prenorm_mean": float(np.mean(norms)), "prenorm_min": float(np.min(norms))}


def main() -> None:
    confirmation = set(json.loads((OUT / "protocol.json").read_text())["protocol"]["confirmation_split"]["families"])
    blocked = json.loads((OUT / "fourier_proposed.json").read_text())
    rows = family_rows(choose_families()["internal_dev"])
    if set(row["family"] for row in rows) & confirmation:
        raise RuntimeError("the confirmation split is in this evaluation")
    proposed = load_proposed()
    spins = {row["spin_id"] for row in rows}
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
    fitted = {}
    prenorms = []
    for row in rows:
        stacked = np.stack([by_spin[row["spin_id"]][azimuth] for azimuth in range(72)])
        unit, info = global_fourier(stacked)
        if not info["identified"] or info["prenorm_min"] <= 1e-8:
            raise RuntimeError(f"{row['spin_id']} is not identified")
        prenorms.append(info["prenorm_mean"])
        for azimuth in range(72):
            fitted[(row["spin_id"], azimuth)] = unit[azimuth]
    payload = np.load(CACHE, allow_pickle=True)
    frozen = {
        (str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64)
        for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])
        if str(spin) in spins
    }
    proposed_structure = structure_report(proposed, rows, pairs, low, high)
    current_structure = structure_report(fitted, rows, pairs, low, high)
    frozen_structure = structure_report(frozen, rows, pairs, low, high)
    scores = family_scores(proposed, fitted, windows, lambda _window: True)
    baseline = family_scores(proposed, proposed, windows, lambda _window: True)
    if sum(row["n"] for row in scores.values()) != len(windows):
        raise RuntimeError("a locked window was dropped")

    def col(scored, key):
        return {family: values[key] for family, values in scored.items()}

    frozen_rank = frozen_structure["rank"]["normalized_effective_rank"]
    frozen_var = frozen_structure["rank"]["mean_variance"]
    frozen_d90 = float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    current_d90 = float(np.mean([row["d90"] for row in current_structure["distances"].values()]))
    within_ratio = float(np.mean(list(current_structure["within_family_variance"].values()))) / float(np.mean(list(proposed_structure["within_family_variance"].values())))
    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(current_structure["distances"], "d5"))
    p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(current_structure["distances"], "p95"))
    preservation = {
        "rank_ratio": current_structure["rank"]["normalized_effective_rank"] / frozen_rank,
        "variance_ratio": current_structure["rank"]["mean_variance"] / frozen_var,
        "d90_ratio": current_d90 / frozen_d90,
        "within_ratio": within_ratio,
    }
    preservation["passed"] = bool(
        preservation["rank_ratio"] >= 0.90
        and preservation["variance_ratio"] >= 0.90
        and 0.90 <= preservation["d90_ratio"] <= 1.10
        and preservation["within_ratio"] >= 0.90
    )
    direction = {
        "excess": contrast(col(baseline, "excess"), col(scores, "excess")),
        "paired": contrast(col(baseline, "paired"), col(scores, "paired")),
        "jerk": contrast(col(baseline, "jerk"), col(scores, "jerk")),
    }
    report = {
        "method": "one Fourier order 2 on all 72 views of a spin",
        "offline_in_sample": True,
        "trained": False,
        "independent_prediction": False,
        "windows_scored": sum(row["n"] for row in scores.values()),
        "prenorm_mean": float(np.mean(prenorms)),
        "distances": {
            "d5": float(np.mean([row["d5"] for row in current_structure["distances"].values()])),
            "p95": float(np.mean([row["p95"] for row in current_structure["distances"].values()])),
            "d5_ratio": d5,
            "p95_ratio": p95,
            "d90": current_d90,
        },
        "direction": direction,
        "preservation": preservation,
        "a_passes": bool(d5["upper95_one_sided"] <= 1.02 and p95["upper95_one_sided"] <= 1.02),
        "direction_passes": bool(direction["excess"]["passes_10"] and direction["paired"]["passes_10"]),
        "abruptness_passes": bool(direction["jerk"]["passes_10"]),
        "blocked_comparison": {
            "d5": blocked["distances"]["fourier_d5"],
            "excess_absolute": blocked["direction_on_locked_windows"]["excess"]["absolute"],
            "jerk_absolute": blocked["direction_on_locked_windows"]["jerk"]["absolute"],
            "within_ratio": blocked["preservation"]["within_ratio"],
            "d90_ratio": blocked["preservation"]["d90_ratio"],
        },
    }
    report["protocol_passes"] = bool(report["a_passes"] and report["direction_passes"] and report["abruptness_passes"] and preservation["passed"])
    (OUT / "fourier_global.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ("windows_scored", "prenorm_mean", "distances", "direction", "preservation", "protocol_passes")}, indent=2))


if __name__ == "__main__":
    main()
