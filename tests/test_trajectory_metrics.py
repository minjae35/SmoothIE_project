"""Locked direction and speed checks. No images and no training."""

from __future__ import annotations

import unittest

import numpy as np

from smoothie.metrics.trajectory import (
    circle_points,
    complete_centers,
    contract_points,
    cosine_distances,
    direction_passes,
    summarize_windows,
    window_scores,
)


def _score(steps):
    return window_scores(circle_points(steps))


class SyntheticPathTest(unittest.TestCase):
    def test_uniform_steps_have_no_excess(self):
        score = _score([5, 5, 5, 5])
        self.assertAlmostEqual(score["alpha_h"], 5.0, places=6)
        self.assertAlmostEqual(score["alpha_coarse"], 10.0, places=6)
        self.assertAlmostEqual(score["excess"], 0.0, places=6)
        self.assertAlmostEqual(score["speed_ratio"], 0.0, places=6)

    def test_alternating_speed_keeps_the_angle_and_raises_the_ratio(self):
        score = _score([2, 8, 2, 8])
        self.assertAlmostEqual(score["alpha_h"], 5.0, places=6)
        self.assertAlmostEqual(score["alpha_coarse"], 10.0, places=6)
        self.assertAlmostEqual(score["excess"], 0.0, places=6)
        self.assertAlmostEqual(score["speed_ratio"], 1.385532686074569, places=6)

    def test_reversed_step_is_a_large_fine_angle(self):
        score = _score([8, -2, 8, -2])
        self.assertAlmostEqual(score["alpha_h"], 177.0, places=6)
        self.assertAlmostEqual(score["alpha_coarse"], 6.0, places=6)
        self.assertAlmostEqual(score["excess"], 174.0, places=6)
        self.assertAlmostEqual(score["speed_ratio"], 1.385532686074569, places=6)

    def test_contraction_preserves_angles_and_shrinks_distance(self):
        raw = circle_points([2, 8, 2, 8])
        original = window_scores(raw)
        contracted = window_scores(contract_points(raw))
        self.assertAlmostEqual(original["excess"], contracted["excess"], places=6)
        self.assertAlmostEqual(original["speed_ratio"], contracted["speed_ratio"], places=6)
        self.assertLess(float(cosine_distances(contract_points(raw)).mean()), float(cosine_distances(raw).mean()) / 50.0)

    def test_raising_only_the_coarse_angle_does_not_reduce_the_paired_score(self):
        proposed = {"alpha_h": 60.0, "alpha_coarse": 40.0, "excess": 40.0, "speed_ratio": 0.2, "fine_left_norm": 0.1, "fine_right_norm": 0.1, "coarse_left_norm": 0.2, "coarse_right_norm": 0.2}
        candidate = dict(proposed)
        candidate["alpha_coarse"] = 80.0
        candidate["excess"] = max(0.0, candidate["alpha_h"] - candidate["alpha_coarse"] / 2.0)
        paired = max(0.0, candidate["alpha_h"] - proposed["alpha_coarse"] / 2.0)
        self.assertAlmostEqual(candidate["excess"], 20.0)
        self.assertAlmostEqual(paired, 40.0)

    def test_a_reversed_window_matches(self):
        forward = window_scores(circle_points([2, 8, 2, 8]))
        backward = window_scores(circle_points([2, 8, 2, 8])[::-1])
        self.assertAlmostEqual(forward["excess"], backward["excess"], places=6)
        self.assertAlmostEqual(forward["speed_ratio"], backward["speed_ratio"], places=6)

    def test_a_gap_does_not_create_a_window(self):
        self.assertEqual(complete_centers([0, 1, 2, 3, 4, 6, 7, 8, 9, 10]), [2, 8])


def _record(excess, speed, fine=0.1, coarse=0.2, alpha_h=20.0, alpha_coarse=10.0):
    score = {
        "alpha_h": alpha_h,
        "alpha_coarse": alpha_coarse,
        "excess": excess,
        "speed_ratio": speed,
        "fine_left_norm": fine,
        "fine_right_norm": fine,
        "coarse_left_norm": coarse,
        "coarse_right_norm": coarse,
    }
    return {"proposed": score, "candidate": dict(score)}


class AggregationTest(unittest.TestCase):
    def test_identical_candidate_passes(self):
        records = [_record(10.0, 0.2) for _ in range(20)]
        summary = summarize_windows(records, tau_fine=0.01, tau_coarse=0.01)
        self.assertTrue(direction_passes(summary, summary))

    def test_constant_and_per_object_constant_fail(self):
        records = [_record(10.0, 0.2) for _ in range(20)]
        for record in records:
            record["candidate"] = None
        summary = summarize_windows(records, tau_fine=0.01, tau_coarse=0.01)
        proposed = summarize_windows([{**record, "candidate": record["proposed"]} for record in records], tau_fine=0.01, tau_coarse=0.01)
        self.assertFalse(direction_passes(summary, proposed))
        self.assertEqual(summary["new_miss_rate"], 1.0)

    def test_deleting_the_largest_five_percent_fails(self):
        records = [_record(float(index), 0.1) for index in range(100)]
        largest = sorted(range(100), key=lambda index: records[index]["candidate"]["excess"])[-5:]
        for index in largest:
            records[index]["candidate"]["fine_left_norm"] = 1e-8
            records[index]["candidate"]["fine_right_norm"] = 1e-8
        summary = summarize_windows(records, tau_fine=0.01, tau_coarse=0.01)
        proposed = summarize_windows([_record(float(index), 0.1) for index in range(100)], tau_fine=0.01, tau_coarse=0.01)
        self.assertGreater(summary["new_miss_rate"], 0.02)
        self.assertFalse(direction_passes(summary, proposed))


if __name__ == "__main__":
    unittest.main()
