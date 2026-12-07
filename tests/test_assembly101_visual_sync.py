"""Synthetic checks for visual sync. No Assembly101 videos."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "data" / "assembly101"))

from measure_assembly101_visual_sync import (  # noqa: E402
    ESTIMATE,
    VALIDATE,
    appearance_preference,
    delay,
    judge_residuals,
    measure_pair,
    place_on_grid,
    ranges_do_not_leak,
)
from smoothie.data.assembly101 import within_half_interval  # noqa: E402


def _bursts(count: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    signal = np.zeros(count, dtype=np.float64)
    shape = np.array([0.2, 0.7, 1.0, 0.7, 0.2])
    for moment in generator.integers(20, count - 20, size=120):
        signal[moment : moment + len(shape)] += shape
    signal += 0.01 * generator.normal(size=count)
    return signal


class VisualSyncTest(unittest.TestCase):
    def test_ranges_stay_disjoint_after_the_lag_margin(self):
        self.assertTrue(ranges_do_not_leak(ESTIMATE, VALIDATE, 2.0))
        self.assertFalse(ranges_do_not_leak((30.0, 150.0), (151.0, 200.0), 2.0))

    def test_half_interval_boundary_is_unchanged(self):
        interval = 1.0 / 60.0
        self.assertTrue(within_half_interval(0.5 * interval, interval))
        self.assertFalse(within_half_interval(0.5 * interval + 1e-9, interval))
        self.assertFalse(judge_residuals([0.009], interval)["passed"])
        self.assertTrue(judge_residuals([0.009], 1.0 / 50.0)["passed"])

    def test_grid_rejects_a_frame_beyond_half_an_interval(self):
        interval = 1.0 / 60.0
        pts = np.array([0.0, interval + 0.25 * interval, 2 * interval + 0.75 * interval])
        energy = np.array([np.nan, 1.0, 2.0])
        grid = place_on_grid(pts, energy, interval, 4)
        self.assertAlmostEqual(grid[1], 1.0)
        self.assertTrue(np.isnan(grid[2]))

    def test_integer_offset_is_recovered_and_held_out(self):
        interval = 1.0 / 60.0
        reference = _bursts(int(80 / interval), 3)
        other = delay(reference, 4.0)
        measured = measure_pair(reference, other, interval, (5.0, 25.0), (40.0, 70.0), 8.0, 1.0)
        self.assertAlmostEqual(measured["intercept_seconds"] / interval, 4.0, delta=0.15)
        self.assertLess(abs(measured["drift_seconds_per_second"]), 0.002)
        self.assertTrue(measured["passed"])
        self.assertLess(measured["held_out"]["max_abs"], 0.5 * interval)

    def test_estimation_does_not_read_the_validation_interval(self):
        interval = 1.0 / 60.0
        reference = _bursts(int(80 / interval), 5)
        other = delay(reference, 3.0)
        intact = measure_pair(reference, other, interval, (5.0, 25.0), (40.0, 70.0), 8.0, 1.0)
        spoiled = other.copy()
        start = int(round(40.0 / interval))
        stop = int(round(70.0 / interval))
        spoiled[start:stop] = 0.0
        contaminated = measure_pair(reference, spoiled, interval, (5.0, 25.0), (40.0, 70.0), 8.0, 1.0)
        self.assertAlmostEqual(intact["intercept_seconds"], contaminated["intercept_seconds"])
        self.assertAlmostEqual(intact["drift_seconds_per_second"], contaminated["drift_seconds_per_second"])
        self.assertFalse(contaminated["passed"])

    def test_smooth_drift_can_pass_when_a_constant_offset_cannot(self):
        interval = 1.0 / 60.0
        count = int(80 / interval)
        reference = _bursts(count, 7)
        frames = np.arange(count, dtype=np.float64)
        other = delay(reference, 1.0 + 0.02 * (frames / 60.0))
        measured = measure_pair(reference, other, interval, (5.0, 25.0), (40.0, 70.0), 8.0, 1.0)
        constant = judge_residuals(measured["constant_held_out_residuals"], interval)
        self.assertFalse(constant["passed"])
        self.assertTrue(measured["passed"])
        self.assertLess(measured["held_out"]["max_abs"], 0.5 * interval)

    def test_picture_disagreement_is_not_the_motion_residual(self):
        frames = []
        for index in range(20):
            image = np.zeros((32, 32), dtype=np.uint8)
            image[10:18, 2 + index : 7 + index] = 220
            frames.append(image)
        frames = np.stack(frames)
        other = np.zeros_like(frames)
        other[3:] = frames[:-3]
        correct = []
        early = []
        for moment in range(8, 15):
            correct.append(
                {
                    "previous": frames[moment - 1],
                    "current": frames[moment],
                    "frames": {lag: other[moment + 3 + lag] for lag in (-2, -1, 0, 1, 2)},
                }
            )
            early.append(
                {
                    "previous": frames[moment - 1],
                    "current": frames[moment],
                    "frames": {lag: other[moment + 1 + lag] for lag in (-2, -1, 0, 1, 2)},
                }
            )
        self.assertEqual(appearance_preference(correct)["estimator_disagreement_frames"], 0)
        self.assertEqual(appearance_preference(early)["estimator_disagreement_frames"], 2)

    def test_unrelated_motion_does_not_pass(self):
        interval = 1.0 / 60.0
        reference = _bursts(int(80 / interval), 1)
        other = _bursts(int(80 / interval), 2)
        measured = measure_pair(reference, other, interval, (5.0, 25.0), (40.0, 70.0), 8.0, 1.0)
        self.assertFalse(measured["passed"])


if __name__ == "__main__":
    unittest.main()
