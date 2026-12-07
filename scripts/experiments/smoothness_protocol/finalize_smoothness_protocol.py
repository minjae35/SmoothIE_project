"""Lock the smoothness protocol and fill the missing speed-abruptness numbers.

No training. Second-order and interpolation features are not in a cache, so
their abruptness is left unmeasured. The confirmation families are named and
not scored.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import CACHE_CHECK, WHOLE, choose_families, family_rows, hash_order, load_pair_table, paired_interval  # noqa: E402
from eval_temporal_cache import apply_filter, load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows, window_vector  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.masked_center import MOVING_AVERAGE, QUADRATIC  # noqa: E402
from smoothie.metrics.trajectory import log_speed_jerk  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "metric_validity"
def family_jerk(table: dict, windows: list[dict]) -> dict[str, float]:
    grouped = defaultdict(list)
    for window in windows:
        value = log_speed_jerk(window_vector(table, window))
        if value is not None:
            grouped[window["family"]].append(value)
    return {family: float(np.mean(values)) for family, values in grouped.items() if values}


def stride_jerk(table: dict, rows: list[dict]) -> dict[str, float]:
    grouped = defaultdict(list)
    for row in rows:
        present = {azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in table and azimuth not in ROI_AZIMUTHS}
        for center in sorted(present):
            slots = [center + 5 * offset for offset in (-2, -1, 0, 1, 2)]
            if row["closed"]:
                slots = [slot % 72 for slot in slots]
            elif any(slot < 0 or slot > 71 for slot in slots):
                continue
            if any(slot not in present for slot in slots):
                continue
            value = log_speed_jerk(np.stack([table[(row["spin_id"], slot)] for slot in slots]))
            if value is not None:
                grouped[row["family"]].append(value)
    return {family: float(np.mean(values)) for family, values in grouped.items() if values}


def gain(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    contrast = paired_interval(reference, candidate)
    keys = sorted(set(reference) & set(candidate))
    baseline = float(np.mean([reference[key] for key in keys]))
    return {
        "relative": -contrast["point"] / baseline,
        "absolute": contrast["point"],
        "ci95": contrast["ci95"],
        "families": contrast["units"],
    }


def main() -> None:
    partitions = choose_families()
    order_module = __import__("pilot_equivariant_split", fromlist=["eligible_order"])
    order = order_module.eligible_order()
    blocked = set(partitions["internal_dev"]) | set(partitions["cache_check"]) | set(order[:416])
    manifest = json.loads(WHOLE.read_text())
    trained = set(manifest["families"])
    pilot_fit = set(partitions["pilot_fit"])
    holdout = set(partitions["internal_dev"])
    check_pool = [family for family in hash_order(order) if family not in trained and family not in pilot_fit and family not in holdout and family not in set(order[:416])]
    confirmation = check_pool[CACHE_CHECK : CACHE_CHECK + 32]
    if len(confirmation) != 32 or set(confirmation) & blocked:
        raise RuntimeError("the confirmation block is not a fresh 32-family slice")
    rows = family_rows(partitions["internal_dev"])
    raw = load_proposed()
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    windows = collect_windows(rows, load_pair_table({row["spin_id"] for row in rows}), low, high)
    filters = {
        "proposed": raw,
        "centered_ma5": apply_filter(raw, rows, MOVING_AVERAGE, (-2, -1, 0, 1, 2), False)[0],
        "centered_quadratic5": apply_filter(raw, rows, QUADRATIC, (-2, -1, 0, 1, 2), False)[0],
    }
    reference = family_jerk(raw, windows)
    reference_stride = stride_jerk(raw, rows)
    measured = {}
    for name, table in filters.items():
        current = family_jerk(table, windows)
        stepped = stride_jerk(table, rows)
        measured[name] = {
            "jerk_mean": float(np.mean(list(current.values()))),
            "versus_proposed": None if name == "proposed" else gain(reference, current),
            "stride5_jerk_mean": float(np.mean(list(stepped.values()))),
            "stride5_versus_proposed": None if name == "proposed" else gain(reference_stride, stepped),
        }
    protocol = {
        "status": "locked_for_future_work",
        "retroactive_judgments": "unchanged",
        "scores": {
            "A": "D(5°) family-equal mean and P95. A future candidate must not exceed Proposed: one-sided 95% upper of the ratio at most 1.02.",
            "direction": "Geometric E and fixed-reference E on windows whose chords clear 1e-6. Both family-equal means must fall by at least 10%, with paired 95% CI upper below 0.",
            "speed_constancy_V": "Auxiliary. |log| of the two central chords. Not a pass gate.",
            "speed_abruptness": "Mean absolute second difference of the four log chord lengths. Same 10% rule and CI as direction. A constant ratio scores zero; an irregular path with the same central ratio does not.",
            "tau_coverage": "Fraction of Proposed-valid windows below the locked tau. Reported beside the geometric means. Not added as 180 degrees or log(2/tau), and not a smoothness failure. The historical 2 percentage point rule stays in the old reports only.",
            "preservation": "Rank and variance at least 0.90 of Frozen, D90 between 0.90 and 1.10 of Frozen, within-family variance at least 0.90 of Proposed.",
            "retrieval": "Required only after the geometry gates pass, on the existing CORe50 development split. Unmeasured retrieval is not treated as preserved.",
        },
        "confirmation_split": {
            "scored_in_this_session": False,
            "definition": "cache-check pool positions 32 through 63, seed-0 eligible order, disjoint from internal-dev, the first 416 eligible positions, the trained families, and the 32-family cache check",
            "n": len(confirmation),
            "families": confirmation,
        },
        "internal_dev_was_used_to_find_the_tau_problem": True,
    }
    report = {
        "protocol": protocol,
        "internal_dev_jerk": measured,
        "not_cached": {
            "second_order": "jerk not computed; checkpoint weights are not a feature cache",
            "weight_space_interpolation": "jerk not computed; mixed weights were not saved as features",
            "fourier_order2": "saved turning and D90 only; jerk was not stored and the fit was not rerun",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
