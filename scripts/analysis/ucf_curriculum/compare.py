"""Apply the gates locked in protocol.json. No threshold is chosen from the scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("/workspace/SmoothIE_project/outputs/smoothie_analysis/ucf_curriculum")


def paired(left, right, rng):
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    draw = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
    return {
        "n": int(len(delta)),
        "point": float(delta.mean()),
        "ci95": [float(np.quantile(draw, 0.025)), float(np.quantile(draw, 0.975))],
    }


def rows(arms, key):
    names = arms["control"]["per_video"]["names"]
    for arm, payload in arms.items():
        if payload["per_video"]["names"] != names:
            raise SystemExit(f"{arm} video order does not match control")
    kept = []
    for index in range(len(names)):
        values = {arm: arms[arm]["per_video"][key][index] for arm in arms}
        if any(value is None for value in values.values()):
            continue
        kept.append(values)
    return kept


def main() -> None:
    arms = {name: json.loads((OUT / name / "eval.json").read_text()) for name in ("control", "early", "late")}
    rng = np.random.default_rng(0)
    adjacent = rows(arms, "adjacent")
    correct = rows(arms, "correct")
    early_motion = [
        (near, far)
        for near, far in zip(arms["early"]["per_video"]["adjacent"], arms["early"]["per_video"]["stride8"])
        if near is not None and far is not None
    ]
    smooth_control = paired([row["early"] for row in adjacent], [row["control"] for row in adjacent], rng)
    smooth_late = paired([row["early"] for row in adjacent], [row["late"] for row in adjacent], rng)
    top_control = paired([row["early"] for row in correct], [row["control"] for row in correct], rng)
    top_late = paired([row["early"] for row in correct], [row["late"] for row in correct], rng)
    motion_point = float(np.mean([far - near for near, far in early_motion])) if early_motion else None
    checks = {
        "control_useful": arms["control"]["top1"] >= 0.10,
        "early_smoother_than_control": smooth_control["ci95"][1] < 0,
        "early_smoother_than_late": smooth_late["ci95"][1] < 0,
        "early_top1_above_control": top_control["point"] >= 0.01 and top_control["ci95"][0] > 0,
        "early_top1_above_late": top_late["point"] >= 0.01 and top_late["ci95"][0] > 0,
        "motion_order": motion_point is not None and motion_point > 0,
        "rank_preserved": arms["early"]["effective_rank"] >= 0.9 * arms["control"]["effective_rank"],
    }
    payload = {
        "top1": {name: arms[name]["top1"] for name in arms},
        "effective_rank": {name: arms[name]["effective_rank"] for name in arms},
        "adjacent_early_minus_control": smooth_control,
        "adjacent_early_minus_late": smooth_late,
        "top1_early_minus_control": top_control,
        "top1_early_minus_late": top_late,
        "early_stride8_minus_stride1": {"n": len(early_motion), "point": motion_point},
        "checks": checks,
        "expand": all(checks.values()),
    }
    (OUT / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
