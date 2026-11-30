"""The pilot gate must follow the written inequalities on a synthetic card."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.decisions.pilot import decide


def _interval(low: float, high: float) -> dict:
    return {"p10": low, "p95": high, "mean": (low + high) / 2}


def _card(**overrides):
    base = {
        "target_mse_drop": 0.08,
        "camera_distance_vs_single": _interval(-0.05, -0.01),
        "rview_vs_single": _interval(-0.04, -0.005),
        "variance_ratio": 0.97,
        "rank_ratio": 0.96,
        "mpjpe_relative_vs_frozen": _interval(-0.01, 0.02),
        "tasks": {
            "retrieval": {
                "proposed": 0.52,
                "frozen": 0.50,
                "single_view": 0.49,
                "level_mcca": 0.48,
                "vs_single": _interval(0.01, 0.04),
                "vs_level": _interval(0.01, 0.05),
                "vs_frozen": _interval(0.005, 0.03),
            }
        },
    }
    base.update(overrides)
    return base


class PilotGateTests(unittest.TestCase):
    def test_go_when_all_three_hold(self):
        self.assertEqual(decide(_card())["status"], "go")

    def test_harm_stops_even_if_another_task_is_better(self):
        card = _card()
        card["tasks"]["video"] = {
            "proposed": 0.20,
            "frozen": 0.30,
            "single_view": 0.29,
            "level_mcca": 0.28,
            "vs_single": _interval(-0.12, -0.04),
            "vs_level": _interval(-0.11, -0.03),
            "vs_frozen": _interval(-0.13, -0.05),
        }
        self.assertEqual(decide(card)["status"], "no_go")

    def test_positive_point_without_interval_is_inconclusive(self):
        card = _card()
        card["tasks"]["retrieval"]["vs_single"] = _interval(-0.002, 0.03)
        self.assertEqual(decide(card)["status"], "inconclusive_utility")

    def test_mse_on_the_training_split_cannot_pass_learnability(self):
        card = _card(target_mse_drop=0.02)
        self.assertFalse(decide(card)["A_learnable"])
        self.assertEqual(decide(card)["status"], "no_go")


if __name__ == "__main__":
    unittest.main()
