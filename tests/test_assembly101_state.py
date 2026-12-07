import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data" / "assembly101"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "assembly101"))

from smoothie.data.assembly101 import stratum_of, view_window
from smoothie.data.assembly101_state import (
    ambiguity_seconds,
    camera_shift,
    clock_from_measurement,
    clock_from_state_windows,
    crosses_state,
    eta_seconds,
    correspondence_ranges,
    extra_fit_recordings,
    negative_ok,
    object_changed,
    object_visible,
    triplet_image_issue,
    page_rows,
    progress_bar,
    run_interior,
    shared_holds,
    stable_runs,
    triplet_candidates,
    triplet_frame_indices,
    uncertainty_from_measurement,
)


def blank():
    return np.zeros((64, 64), dtype=np.float64)


def marked(slot: int, value: float = 0.2):
    image = blank()
    image.ravel()[slot * 256 : (slot + 1) * 256] = value
    return image


def sequence(slots, count):
    return [marked(slot) for slot in slots for _ in range(count)]


def grid(count, step=0.25):
    return np.arange(count, dtype=np.float64) * step


def view(frames, amount):
    """A different viewpoint. The added level stays below the change gate."""
    return [np.clip(frame + amount, 0.0, 1.0) for frame in frames]


def stamped(frames):
    """One unique pixel per frame, too small to count as a new state."""
    output = []
    for index, frame in enumerate(frames):
        image = frame.copy()
        image.ravel()[index] = 0.02
        output.append(image)
    return output


class StableStateTests(unittest.TestCase):
    def test_same_hold_accepts_a_pair_and_a_four_second_negative(self):
        # A state lasts two seconds, so a 4 second step always leaves it.
        one = sequence(range(10), 8)
        times = grid(len(one))
        clocks = [{"intercept": 0.0, "slope": 0.0, "uncertainty": 0.05}] * 3
        result = triplet_candidates("same-hold", times, [one, view(one, 0.01), view(one, 0.02)], clocks)
        self.assertGreater(len(result["selected"]), 0)
        self.assertEqual(result["rejected_cross_state"], 0)

    def test_short_hold_is_removed_by_the_measured_uncertainty(self):
        times = grid(3)
        run = stable_runs([blank(), blank(), marked(1)])[0]
        self.assertIsNone(run_interior(times, run, 0.2))

    def test_a_shift_into_another_state_is_rejected(self):
        one = sequence(range(10), 8)
        times = grid(len(one))
        same = {"intercept": 0.0, "slope": 0.0, "uncertainty": 0.05}
        jumped = {"intercept": 3.0, "slope": 0.0, "uncertainty": 0.05}
        result = triplet_candidates("cross-state", times, [one, view(one, 0.01), view(one, 0.02)], [same, jumped, same])
        paired_with_jump = [item for item in result["selected"] if item["other"] == 1 or item["anchor"] == 1]
        self.assertEqual(paired_with_jump, [])
        self.assertGreater(result["rejected_cross_state"], 0)

    def test_four_second_negative_fails_while_the_hold_continues(self):
        one = stamped(sequence([0], 40))
        times = grid(len(one))
        clocks = [{"intercept": 0.0, "slope": 0.0, "uncertainty": 0.05}] * 3
        result = triplet_candidates("still-holding", times, [one, view(one, 0.01), view(one, 0.02)], clocks)
        self.assertEqual(result["selected"], [])
        self.assertGreater(result["rejected_negative"], 0)

    def test_a_cut_on_the_negative_path_rejects_the_triplet(self):
        hold = sequence([0], 8)
        flash = [np.ones((64, 64), dtype=np.float64)]
        later = sequence([1], 28)
        one = hold + flash + later
        times = grid(len(one))
        self.assertTrue(crosses_state(one, times, 1.0, 5.0))
        self.assertFalse(negative_ok(one, one, times, 1.0, 1.0, 1))
        clean = sequence([0], 16) + sequence([1], 24)
        self.assertTrue(negative_ok(clean, clean, grid(len(clean)), 1.0, 1.0, 1))

    def test_exact_duplicate_center_is_rejected(self):
        # The negative changes, but the anchor and the other view are the same pixels.
        one = sequence([0], 16) + sequence([1], 24)
        times = grid(len(one))
        clocks = [{"intercept": 0.0, "slope": 0.0, "uncertainty": 0.05}] * 3
        copied = [frame.copy() for frame in one]
        result = triplet_candidates("duplicate", times, [one, copied, one], clocks)
        # pair (0, 1) compares two identical sequences, so those strata are duplicates.
        self.assertTrue(all(not (item["anchor"] == 0 and item["other"] == 1) for item in result["selected"]))
        self.assertGreater(result["rejected_duplicate"], 0)

    def test_undefined_correspondence_makes_no_pairs(self):
        measured = {
            "intercept_seconds": None,
            "validation_windows": [],
            "held_out_residuals": [],
        }
        self.assertIsNone(uncertainty_from_measurement(measured))
        one = sequence([0], 16) + sequence([1], 24)
        times = grid(len(one))
        reference = {"intercept": 0.0, "slope": 0.0, "uncertainty": 0.05}
        result = triplet_candidates("missing-clock", times, [one, one, one], [reference, None, reference])
        self.assertEqual(result["selected"], [])
        self.assertGreater(result["skipped_no_correspondence"], 0)

    def test_a_large_held_out_residual_is_uncertainty_not_a_passed_clock(self):
        measured = {
            "intercept_seconds": 0.02,
            "drift_seconds_per_second": 0.0,
            "validation_windows": [
                {"distinct": True, "saturated": False, "offset_seconds": 0.08},
                {"distinct": True, "saturated": False, "offset_seconds": 0.09},
            ],
            "held_out_residuals": [0.06592, -0.01],
        }
        self.assertAlmostEqual(uncertainty_from_measurement(measured), 0.06592)
        missing_peak = {
            "intercept_seconds": 0.02,
            "validation_windows": [{"distinct": False, "saturated": False, "offset_seconds": None}],
            "held_out_residuals": [np.nan],
        }
        self.assertIsNone(uncertainty_from_measurement(missing_peak))

    def test_an_indistinct_window_is_skipped_and_does_not_set_the_uncertainty(self):
        measured = {
            "intercept_seconds": 0.01,
            "drift_seconds_per_second": 0.0,
            "validation_windows": [
                {"center": 244.0, "distinct": True, "saturated": False, "offset_seconds": 0.02},
                {"center": 252.0, "distinct": False, "saturated": False, "offset_seconds": 0.2},
                {"center": 260.0, "distinct": True, "saturated": False, "offset_seconds": 0.03},
            ],
            "held_out_residuals": [0.01, 0.19, 0.06592],
        }
        clock = clock_from_measurement(measured)
        self.assertAlmostEqual(clock["uncertainty"], 0.06592)
        self.assertEqual(clock["excluded"], [[248.0, 256.0]])
        one = sequence(range(10), 8)
        times = grid(len(one))
        clocks = [clock, clock, clock]
        # The excluded span is outside this short sequence, so pairs are still available.
        result = triplet_candidates("partial-window", times, [one, view(one, 0.01), view(one, 0.02)], clocks)
        self.assertGreater(len(result["selected"]), 0)

    def test_shared_hold_does_not_include_a_run_shorter_than_the_uncertainty(self):
        times = grid(6)
        runs = stable_runs([blank()] * 6)
        short = stable_runs([blank(), blank()])
        self.assertEqual(shared_holds(times, runs, short, 0.0, 0.2), [])
        anchor, other = camera_shift(0.0, 0.0, 0.05, 0.0, 1.0)
        self.assertAlmostEqual(other - anchor, 0.05)

    def test_a_nearby_rival_stays_inside_one_sample_and_a_distant_one_does_not(self):
        lags = np.arange(-20, 21)
        scores = np.full(lags.shape, 0.1)
        scores[20] = 0.9
        scores[22] = 0.86
        self.assertLessEqual(ambiguity_seconds(lags, scores, 1 / 60), 0.25)
        scores[40] = 0.88
        self.assertGreater(ambiguity_seconds(lags, scores, 1 / 60), 0.25)
        estimate = [
            {"center": 40.0, "offset_seconds": 0.02, "peak": 0.8, "saturated": False, "ambiguity_seconds": 0.03},
            {"center": 80.0, "offset_seconds": 0.03, "peak": 0.8, "saturated": False, "ambiguity_seconds": 0.04},
        ]
        held = [
            {"center": 250.0, "offset_seconds": 0.025, "peak": 0.8, "saturated": False, "ambiguity_seconds": 0.05},
            {"center": 258.0, "offset_seconds": 0.09, "peak": 0.8, "saturated": False, "ambiguity_seconds": 0.05},
            {"center": 266.0, "offset_seconds": 0.2, "peak": 0.8, "saturated": False, "ambiguity_seconds": 1.5},
        ]
        clock = clock_from_state_windows(estimate, held)
        self.assertIsNotNone(clock)
        self.assertGreaterEqual(clock["uncertainty"], 0.05)
        self.assertEqual(len(clock["excluded"]), 1)

    def test_frame_indices_follow_each_camera_clock(self):
        pts = [np.arange(0, 20, 1 / 60), np.arange(0.0, 20, 1 / 60) + 0.05]
        item = {"anchor": 0, "other": 1, "sign": 1, "anchor_time": 2.0, "other_time": 2.05}
        frames = triplet_frame_indices(item, pts)
        self.assertEqual(frames["anchor_frame"], 120)
        self.assertEqual(frames["positive_frame"], 120)
        self.assertEqual(frames["negative_frame"], 360)

    def test_extra_fit_keeps_the_locked_order_and_skips_the_pilot(self):
        chosen = extra_fit_recordings(["pilot", "second", "third", "fourth"], "pilot", 2)
        self.assertEqual(chosen, ["second", "third"])

    def test_progress_eta_starts_unknown_and_then_counts_the_remainder(self):
        self.assertIsNone(eta_seconds(0, 10, 5.0))
        self.assertAlmostEqual(eta_seconds(2, 10, 4.0), 16.0)
        self.assertIn("2/10", progress_bar(2, 10, 4.0))
        self.assertIn("ETA", progress_bar(2, 10, 4.0))
        self.assertEqual(page_rows([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]])

    def test_a_finished_state_scan_is_reused_only_when_the_file_still_matches(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import prepare_assembly101_state as prepare

        files = {"C10095_rgb.mp4": {"sha256": "abc", "bytes": 3}}
        stats = {"C10095_rgb.mp4": {"bytes": 3, "mtime_ns": 5}}
        saved = {
            "scan_version": prepare.STATE_SCAN_VERSION,
            "status": "ready",
            "recording": "rec",
            "role": "fit",
            "sources_verified": True,
            "source_stat": stats,
            "correspondence_spread_is_sync_error_bound": False,
            "sha256": {"C10095_rgb.mp4": "abc"},
            "bytes": {"C10095_rgb.mp4": 3},
            "triplets": [],
            "eligible": {},
            "selected_triplets": 0,
        }
        self.assertTrue(prepare.partial_reusable(saved, files, "fit", stats))
        changed = dict(saved)
        changed["sha256"] = {"C10095_rgb.mp4": "other"}
        self.assertFalse(prepare.partial_reusable(changed, files, "fit", stats))
        claimed = dict(saved)
        claimed["correspondence_spread_is_sync_error_bound"] = True
        self.assertFalse(prepare.partial_reusable(claimed, files, "fit", stats))
        touched = {"C10095_rgb.mp4": {"bytes": 3, "mtime_ns": 9}}
        self.assertFalse(prepare.partial_reusable(saved, files, "fit", touched))
        self.assertFalse(prepare.partial_reusable(saved, files, "diagnostic", stats))
        broken = dict(saved)
        broken["triplets"] = [{"t": 10, "stratum": 99, "anchor": 0, "other": 1, "sign": 1, "anchor_frame": 1, "positive_frame": 1, "negative_frame": 1}]
        broken["eligible"] = {"10": 99}
        broken["selected_triplets"] = 1
        self.assertFalse(prepare.partial_reusable(broken, files, "fit", stats))

    def test_videotoolbox_is_used_only_when_its_frames_match(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from pilot_assembly101_state import select_hwaccel

        self.assertEqual(select_hwaccel({"videotoolbox", "cuda"}, True), ["-hwaccel", "videotoolbox"])
        self.assertEqual(select_hwaccel({"videotoolbox"}, False), [])
        self.assertEqual(select_hwaccel({"cuda"}, True), [])

    def test_selected_frames_stay_in_their_keyframe_group(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from prepare_assembly101_rgb import group_by_keyframe

        groups = group_by_keyframe([0, 10, 250, 499, 500], [0, 250, 500])
        self.assertEqual(groups, {0: [0, 10], 250: [250, 499], 500: [500]})

    def test_a_short_recording_adds_no_triplets(self):
        times = np.arange(0.0, 2.0, 0.25)
        rois = [[np.zeros((4, 4)) for _ in times] for _ in range(3)]
        clocks = [{"intercept": 0.0, "slope": 0.0, "uncertainty": 0.0, "excluded": []} for _ in range(3)]
        result = triplet_candidates("rec", times, rois, clocks)
        self.assertEqual(result["selected"], [])
        empty = triplet_candidates("rec", np.asarray([]), rois, clocks)
        self.assertEqual(empty["selected"], [])

    def test_quality_gate_recomputes_permission_instead_of_trusting_the_file(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from train_assembly101 import quality_gate
        from smoothie.data.assembly101 import DIAGNOSTIC_RECORDINGS, REVISION

        report = {
            "revision": REVISION,
            "training_allowed": False,
            "fit_complete": True,
            "diagnostic_complete": True,
            "diagnostic_missing": [],
            "diagnostic_empty": [],
            "diagnostic_expected": DIAGNOSTIC_RECORDINGS,
            "timecode_mask_verified": True,
            "human_review": {"sync_visibility_failures": 0, "state_difference_confirmed": 80},
        }
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            (cache / "quality_report.json").write_text(json.dumps(report))
            self.assertTrue(quality_gate(cache)["training_allowed"])
            report["training_allowed"] = True
            report["timecode_mask_verified"] = False
            (cache / "quality_report.json").write_text(json.dumps(report))
            self.assertFalse(quality_gate(cache)["training_allowed"])

    def test_frame_index_keeps_the_selected_order_and_slots(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import prepare_assembly101_state as prepare

        fit = [{"recording": "a", "t": 8, "stratum": stratum_of("a", 8)}]
        diagnostic = {"recordings": {"b": [{"recording": "b", "t": 12, "stratum": stratum_of("b", 12)}]}}
        index = [
            {"split": "fit", "recording": "a", "t": 8, "stratum": fit[0]["stratum"], "frames": [0, 1, 2]},
            {"split": "diagnostic", "recording": "b", "t": 12, "stratum": diagnostic["recordings"]["b"][0]["stratum"], "frames": [3, 4, 5]},
        ]
        self.assertTrue(prepare.index_matches(index, fit, diagnostic))
        swapped = [dict(index[0], frames=[0, 1, 4]), index[1]]
        self.assertFalse(prepare.index_matches(swapped, fit, diagnostic))

    def test_shorter_recordings_keep_the_estimate_and_held_out_spans_apart(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from measure_assembly101_visual_sync import ranges_do_not_leak

        long_ranges = correspondence_ranges(400.0)
        self.assertEqual(long_ranges, ((30.0, 150.0), (240.0, 360.0)))
        short_ranges = correspondence_ranges(180.0)
        self.assertIsNotNone(short_ranges)
        estimate, validate = short_ranges
        self.assertTrue(ranges_do_not_leak(estimate, validate, 2.0))
        self.assertLess(estimate[1], validate[0])
        self.assertGreaterEqual(estimate[1] - estimate[0], 16.0)
        self.assertGreaterEqual(validate[1] - validate[0], 16.0)
        self.assertIsNone(correspondence_ranges(40.0))

    def test_stable_state_gate_checks_the_saved_frames_and_keeps_the_sync_failure(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from smoothie.data.assembly101 import REVISION
        from train_assembly101 import quality_gate

        fit_stratum = stratum_of("fit-rec", 8)
        diagnostic_stratum = stratum_of("diag-rec", 12)
        index = [
            {"split": "fit", "recording": "fit-rec", "t": 8, "stratum": fit_stratum, "frames": [0, 1, 2]},
            {"split": "diagnostic", "recording": "diag-rec", "t": 12, "stratum": diagnostic_stratum, "frames": [3, 4, 5]},
        ]
        report = {
            "revision": REVISION,
            "selection": "stable-state",
            "training_allowed": False,
            "correspondence_spread_is_sync_error_bound": False,
            "meets_existing_timing_rule": False,
            "fit_complete": True,
            "fit_selected": 1,
            "diagnostic_complete": True,
            "diagnostic_missing": [],
            "diagnostic_empty": [],
            "diagnostic_expected": 1,
            "diagnostic_selected": 1,
            "frames_written": 6,
            "timecode_mask_verified": False,
            "human_review": {"sync_visibility_failures": 1, "state_difference_confirmed": 80},
        }
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            (cache / "frame_index.json").write_text(json.dumps(index))
            np.save(cache / "frames.npy", np.zeros((6, 224, 224, 3), dtype=np.uint8))
            (cache / "quality_report.json").write_text(json.dumps(report))
            with (
                patch("train_assembly101.DIAGNOSTIC_RECORDINGS", 1),
                patch("smoothie.data.assembly101_state.FIT_QUOTA", 1),
                patch("smoothie.data.assembly101_state.DIAGNOSTIC_RECORDINGS", 1),
                patch("smoothie.data.assembly101_state.DIAGNOSTIC_PER_RECORDING", 1),
            ):
                self.assertTrue(quality_gate(cache)["training_allowed"])
                report["meets_existing_timing_rule"] = True
                (cache / "quality_report.json").write_text(json.dumps(report))
                self.assertFalse(quality_gate(cache)["training_allowed"])
                report["meets_existing_timing_rule"] = False
                report["timecode_mask_verified"] = False
                (cache / "frames.npy").unlink()
                (cache / "quality_report.json").write_text(json.dumps(report))
                decision = quality_gate(cache)
                self.assertFalse(decision["training_allowed"])
                self.assertNotIn("timecode", decision["reason"])

    def test_hand_motion_is_not_an_object_change_and_a_hidden_part_is_rejected(self):
        left, top, side = view_window(0, 1920, 1080)
        self.assertEqual((left, top, side), (420, 0, 1080))
        left, top, side = view_window(2, 1920, 1080)
        self.assertEqual((left, top, side), (720, 600, 480))
        before = np.full((96, 96, 3), 230, dtype=np.uint8)
        after = before.copy()
        before[40:58, 40:58] = (180, 40, 40)
        after[40:58, 40:58] = (180, 40, 40)
        after[:18, :] = (200, 160, 130)
        self.assertTrue(object_visible(before))
        self.assertFalse(object_changed(before, after))
        moved = before.copy()
        moved[40:58, 40:58] = 230
        moved[60:78, 60:78] = (180, 40, 40)
        self.assertTrue(object_changed(before, moved))
        empty = np.full((96, 96, 3), 230, dtype=np.uint8)
        self.assertFalse(object_visible(empty))
        self.assertEqual(triplet_image_issue(before, after, before, after), "hands")
        self.assertEqual(triplet_image_issue(empty, empty, before, moved), "hidden")
        self.assertIsNone(triplet_image_issue(before, moved, before, moved))


if __name__ == "__main__":
    unittest.main()
