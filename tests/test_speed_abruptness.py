"""Speed cases that the locked trajectory tests do not cover.

Constant steps, alternating steps, and a reversed step stay in
``test_trajectory_metrics.py``.
"""

from __future__ import annotations

import unittest

import numpy as np

from smoothie.metrics.trajectory import circle_points, log_speed_jerk, log_speed_ratio


def points_from_chords(chords: list[float]) -> np.ndarray:
    steps = [float(np.degrees(2.0 * np.arcsin(chord / 2.0))) for chord in chords]
    return circle_points(steps)


class SpeedAbruptnessTest(unittest.TestCase):
    def test_constant_ratio_and_irregular_path_share_v_but_not_jerk(self) -> None:
        smooth = points_from_chords([0.04, 0.08, 0.16, 0.32])
        irregular = points_from_chords([0.16, 0.08, 0.16, 0.04])
        smooth_v = log_speed_ratio(smooth[2] - smooth[1], smooth[3] - smooth[2])
        irregular_v = log_speed_ratio(irregular[2] - irregular[1], irregular[3] - irregular[2])
        self.assertAlmostEqual(smooth_v, irregular_v, places=6)
        self.assertLess(log_speed_jerk(smooth), 1e-6)
        self.assertGreater(log_speed_jerk(irregular), 1.0)

    def test_deceleration_matches_acceleration(self) -> None:
        faster = points_from_chords([0.04, 0.08, 0.16, 0.32])
        slower = points_from_chords([0.32, 0.16, 0.08, 0.04])
        self.assertAlmostEqual(log_speed_jerk(faster), log_speed_jerk(slower), places=6)
        faster_v = log_speed_ratio(faster[2] - faster[1], faster[3] - faster[2])
        slower_v = log_speed_ratio(slower[2] - slower[1], slower[3] - slower[2])
        self.assertAlmostEqual(faster_v, slower_v, places=6)

    def test_unimodal_change_is_smoother_than_a_reversal(self) -> None:
        unimodal = points_from_chords([0.06, 0.10, 0.12, 0.09])
        reversal = points_from_chords([0.06, 0.12, 0.06, 0.12])
        self.assertLess(log_speed_jerk(unimodal), log_speed_jerk(reversal))


if __name__ == "__main__":
    unittest.main()
