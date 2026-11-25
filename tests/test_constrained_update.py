"""Unit checks for post-update constraint helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.engine.constrained_update import (  # noqa: E402
    dual_batch_ok,
    evaluate_constraints,
    relative_pair_progress,
)


def test_dual_batch_requires_both():
    before = {"direction": 1.0, "speed": 0.5}
    assert dual_batch_ok(before, {"direction": 0.9, "speed": 0.4})
    assert not dual_batch_ok(before, {"direction": 0.9, "speed": 0.6})
    assert not dual_batch_ok(before, {"direction": 1.1, "speed": 0.4})


def test_constraint_rejects_rank_and_drift():
    ok = evaluate_constraints(
        d5_ratio=1.0,
        p95_ratio=1.0,
        rank_ratio=0.95,
        variance_ratio=0.95,
        d90_ratio=1.0,
        within_ratio=0.95,
        anchor_mean=0.001,
        cross_delta=0.0,
        chord_ratio=1.0,
        miss_increase=0.0,
    )
    assert ok.passed
    bad = evaluate_constraints(
        d5_ratio=1.0,
        p95_ratio=1.0,
        rank_ratio=0.5,
        variance_ratio=0.95,
        d90_ratio=1.0,
        within_ratio=0.95,
        anchor_mean=0.05,
        cross_delta=0.0,
        chord_ratio=1.0,
        miss_increase=0.0,
    )
    assert not bad.passed
    assert "rank" in bad.reasons
    assert "anchor_drift" in bad.reasons


def test_relative_progress_balance():
    progress = relative_pair_progress({"direction": 2.0, "speed": 1.0}, {"direction": 1.0, "speed": 0.5})
    assert np.isclose(progress["direction_rel"], 0.5)
    assert np.isclose(progress["speed_rel"], 0.5)
    assert np.isclose(progress["balanced"], 0.5)
