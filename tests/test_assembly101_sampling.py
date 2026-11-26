"""Synthetic checks for the locked Assembly101 sampling rules. No videos."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from smoothie.data.assembly101 import (
    CAMERAS,
    CHANGE_FRACTION,
    CHANGE_LEVEL,
    CUT_LEVEL,
    FIT_QUOTA,
    Stream,
    anchor_times,
    cache_bytes,
    center_square,
    change_fraction,
    common_times,
    crosses_cut,
    diagnostic_coverage,
    diagnostic_times,
    file_timestamp,
    exact_duplicate,
    exposure_versus_abo,
    frame_interval,
    nearest_frame,
    overlap_bounds,
    pair_and_sign,
    roi64,
    select_times,
    smpte_seconds,
    state_changed,
    stratum_of,
    timing_ok,
    triplet_loss,
    within_half_interval,
)


def _eligible(recordings: int, seconds: int) -> dict:
    found = {}
    for index in range(recordings):
        name = f"rec-{index:03d}"
        found[name] = {second: stratum_of(name, second) for second in range(seconds)}
    return found


class SyncTest(unittest.TestCase):
    def test_smpte_clock_does_not_equate_start_pts(self):
        left = Stream(pts=np.asarray([10.0, 10.0 + 1 / 60]), smpte_start=100.0)
        right = Stream(pts=np.asarray([0.5, 0.5 + 1 / 60]), smpte_start=100.0)
        self.assertAlmostEqual(common_times(left)[0], 100.0)
        self.assertAlmostEqual(common_times(right)[0], 100.0)
        self.assertNotAlmostEqual(left.pts[0], right.pts[0])

    def test_drop_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            smpte_seconds("01:02:03;04")

    def test_half_interval_keeps_the_boundary(self):
        self.assertTrue(within_half_interval(1 / 120, 1 / 60))
        self.assertFalse(within_half_interval(1 / 120 + 1e-9, 1 / 60))

    def test_anchor_times_exclude_four_seconds(self):
        times = anchor_times(0.0, 20.0)
        self.assertEqual(int(times[0]), 5)
        self.assertEqual(int(times[-1]), 15)

    def test_overlap_uses_the_shared_smpte_range(self):
        streams = [
            Stream(np.arange(0, 30, 1 / 60), 0.0),
            Stream(np.arange(2, 28, 1 / 60), 1.0),
            Stream(np.arange(0, 40, 1 / 60), 0.5),
        ]
        start, end = overlap_bounds(streams)
        clocks = [common_times(stream) for stream in streams]
        self.assertAlmostEqual(start, max(float(clock[0]) for clock in clocks))
        self.assertAlmostEqual(end, min(float(clock[-1]) for clock in clocks))
        self.assertAlmostEqual(start, 1.0)

    def test_ffmpeg_seek_uses_file_pts_not_smpte(self):
        stream = Stream(pts=np.asarray([10.0, 10.0 + 1 / 60]), smpte_start=3661.5)
        clock = common_times(stream)
        self.assertAlmostEqual(clock[1], 3661.5 + 1 / 60)
        self.assertAlmostEqual(file_timestamp(stream, 1), 10.0 + 1 / 60)
        self.assertGreater(abs(file_timestamp(stream, 1) - clock[1]), 1.0)

    def test_nearest_frame_and_positive_gap(self):
        times = np.arange(0, 2, 1 / 60)
        index, error = nearest_frame(times, 0.5)
        self.assertLessEqual(abs(error), 0.5 * frame_interval(times))
        self.assertTrue(timing_ok(error, error, error, 0.0, frame_interval(times)))
        self.assertFalse(timing_ok(0.02, 0.0, 0.0, 0.0, 1 / 60))


class RoiTest(unittest.TestCase):
    def test_center_square_of_a_wide_frame(self):
        self.assertEqual(center_square(1920, 1080), (420, 0, 1080))

    def test_state_change_needs_both_cameras(self):
        quiet = np.zeros((64, 64))
        moved = np.zeros((64, 64))
        moved[:32] = 1.0
        self.assertGreaterEqual(change_fraction(quiet, moved), CHANGE_FRACTION)
        self.assertTrue(state_changed(quiet, moved, quiet, moved))
        self.assertFalse(state_changed(quiet, moved, quiet, quiet))

    def test_change_level_is_the_locked_count(self):
        before = np.zeros((64, 64))
        after = np.zeros((64, 64))
        after[0, 0] = CHANGE_LEVEL
        self.assertEqual(change_fraction(before, after), 0.0)
        after[0, 0] = CHANGE_LEVEL + 1e-6
        self.assertEqual(change_fraction(before, after), 1 / 4096)

    def test_cut_uses_the_raw_mean(self):
        left = np.zeros((64, 64))
        right = np.full((64, 64), CUT_LEVEL)
        self.assertFalse(crosses_cut([left, right]))
        right = np.full((64, 64), CUT_LEVEL + 0.01)
        self.assertTrue(crosses_cut([left, right]))

    def test_roi_is_deterministic_and_uses_the_center(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[:, 420:1500] = 255
        first = roi64(image)
        second = roi64(image)
        self.assertTrue(np.allclose(first, second))
        self.assertGreater(first.mean(), 0.99)

    def test_exact_duplicate_frames_are_rejected(self):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        other = frame.copy()
        other[0, 0] = 1
        self.assertTrue(exact_duplicate([frame, frame, other]))
        self.assertFalse(exact_duplicate([frame, other]))


class SelectionTest(unittest.TestCase):
    def test_twelve_combinations_cover_pairs_and_signs(self):
        found = {pair_and_sign(stratum) for stratum in range(12)}
        self.assertEqual(len(found), 12)
        self.assertEqual(len({pair for pair, _sign in found}), 6)

    def test_quota_balances_when_every_time_is_eligible(self):
        selected = select_times(_eligible(30, 80), 240)
        self.assertTrue(selected["complete"])
        self.assertEqual(len(selected["selected"]), 240)
        self.assertLessEqual(selected["balance"], 1)
        self.assertEqual(len({(row["recording"], row["t"]) for row in selected["selected"]}), 240)

    def test_short_pool_does_not_invent_times(self):
        selected = select_times(_eligible(1, 3), FIT_QUOTA)
        self.assertFalse(selected["complete"])
        self.assertLess(len(selected["selected"]), FIT_QUOTA)

    def test_diagnostic_records_an_empty_recording(self):
        eligible = _eligible(2, 40)
        eligible["rec-empty"] = {}
        report = diagnostic_times(eligible)
        self.assertIn("rec-empty", report["empty"])
        self.assertFalse(report["complete"])

    def test_missing_diagnostic_recording_fails_coverage(self):
        eligible = _eligible(1, 80)
        report = diagnostic_coverage(["rec-000", "rec-missing"], eligible)
        self.assertIn("rec-missing", report["missing"])
        self.assertIn("rec-missing", report["empty"])
        self.assertFalse(report["complete"])
        self.assertNotIn("rec-missing", report["recordings"])

    def test_present_diagnostic_recordings_can_pass(self):
        eligible = _eligible(2, 80)
        report = diagnostic_coverage(["rec-000", "rec-001"], eligible)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["empty"], [])
        self.assertTrue(report["complete"])

    def test_cameras_are_the_locked_three(self):
        self.assertEqual(CAMERAS, ("C10095_rgb.mp4", "C10119_rgb.mp4", "C10395_rgb.mp4"))


class LossTest(unittest.TestCase):
    def test_margin_is_zero_when_the_positive_is_closer(self):
        anchor = torch.tensor([[1.0, 0.0]], requires_grad=True)
        positive = torch.tensor([[0.9, 0.1]], requires_grad=True)
        negative = torch.tensor([[0.0, 1.0]], requires_grad=True)
        loss = triplet_loss(anchor, positive, negative)
        self.assertEqual(float(loss.detach()), 0.0)

    def test_gradient_reaches_all_three_branches(self):
        anchor = torch.tensor([[1.0, 0.0]], requires_grad=True)
        positive = torch.tensor([[0.0, 1.0]], requires_grad=True)
        negative = torch.tensor([[0.6, 0.8]], requires_grad=True)
        loss = triplet_loss(anchor, positive, negative)
        self.assertGreater(float(loss.detach()), 0.0)
        grads = torch.autograd.grad(loss, (anchor, positive, negative))
        self.assertTrue(all(grad is not None and float(grad.abs().sum()) > 0 for grad in grads))

    def test_exposure_adds_only_the_triplets(self):
        report = exposure_versus_abo()
        self.assertEqual(report["abo_only_student_exposures"], 512_000)
        self.assertEqual(report["assembly_student_exposures"], 560_000)
        self.assertEqual(report["assembly_triplets"], 16_000)
        self.assertEqual(cache_bytes(), (16_000 * 3 + 32 * 32 * 3 + 100) * 224 * 224 * 3)


if __name__ == "__main__":
    unittest.main()
