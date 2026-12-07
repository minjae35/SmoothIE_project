"""Preprocessor checks that do not need the Assembly101 videos."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "data" / "assembly101"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "assembly101"))

from diagnose_assembly101_sync import container_signals, diagnose_recording, overlay_hint  # noqa: E402
from prepare_assembly101_rgb import (  # noqa: E402
    SCAN_VERSION,
    SyncSignalError,
    StableVideoError,
    decode_indices,
    load_partial,
    open_video,
    partial_is_reusable,
    save_partial,
)
from smoothie.data.assembly101 import CAMERAS, DIAGNOSTIC_RECORDINGS, REVISION, common_times, file_timestamp  # noqa: E402
from train_assembly101 import quality_gate  # noqa: E402


def _files() -> dict:
    return {camera: {"sha256": f"digest-{camera}", "bytes": 10 + index} for index, camera in enumerate(CAMERAS)}


def _ready(recording: str = "rec") -> dict:
    return {
        "scan_version": SCAN_VERSION,
        "status": "ready",
        "recording": recording,
        "role": "fit",
        "sha256": {camera: row["sha256"] for camera, row in _files().items()},
        "bytes": {camera: row["bytes"] for camera, row in _files().items()},
        "smpte_start": [3600.0, 3600.0, 3600.0],
        "width": [32, 32, 32],
        "height": [32, 32, 32],
        "pts": [np.asarray([2.0, 2.1, 2.2]), np.asarray([4.0, 4.1, 4.2]), np.asarray([1.0, 1.1, 1.2])],
        "eligible": {12: 3},
        "start": 3600.0,
        "end": 3602.0,
        "ffmpeg_calls": 3,
        "clock_check": [{"camera": 0, "frame": 0, "smpte": 3600.0, "file_pts": 2.0}],
    }


class ResumeTest(unittest.TestCase):
    def test_a_finished_recording_is_reused_without_a_new_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            save_partial(cache, _ready())
            loaded = load_partial(cache, "rec", _files())
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["eligible"], {12: 3})
            self.assertEqual(loaded["clock_check"][0]["file_pts"], 2.0)
            self.assertTrue(np.allclose(loaded["pts"][0], [2.0, 2.1, 2.2]))

    def test_changed_source_is_not_reused(self):
        saved = _ready()
        files = _files()
        files[CAMERAS[0]] = {"sha256": "other", "bytes": files[CAMERAS[0]]["bytes"]}
        self.assertFalse(partial_is_reusable(saved, files))

    def test_other_block_at_the_current_version_is_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            payload = {
                "scan_version": SCAN_VERSION,
                "status": "blocked",
                "recording": "rec",
                "role": "diagnostic",
                "sha256": {camera: row["sha256"] for camera, row in _files().items()},
                "bytes": {camera: row["bytes"] for camera, row in _files().items()},
                "eligible": {},
                "reason": "the cameras have no common time overlap",
            }
            save_partial(cache, payload)
            loaded = load_partial(cache, "rec", _files())
            self.assertEqual(loaded["status"], "blocked")
            self.assertNotIn("pts", loaded)

    def test_missing_smpte_block_is_not_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            payload = {
                "scan_version": 1,
                "status": "blocked",
                "recording": "rec",
                "role": "fit",
                "sha256": {camera: row["sha256"] for camera, row in _files().items()},
                "bytes": {camera: row["bytes"] for camera, row in _files().items()},
                "eligible": {},
                "reason": "missing SMPTE timecode",
            }
            save_partial(cache, payload)
            self.assertIsNone(load_partial(cache, "rec", _files()))
            self.assertFalse((cache / "partial" / "rec.json").exists())
            self.assertTrue((cache / "partial" / "rec.stale.json").exists())
            self.assertFalse(issubclass(SyncSignalError, StableVideoError))


class GateTest(unittest.TestCase):
    def _report(self) -> dict:
        return {
            "revision": REVISION,
            "fit_complete": True,
            "diagnostic_complete": True,
            "diagnostic_missing": [],
            "diagnostic_empty": [],
            "diagnostic_expected": DIAGNOSTIC_RECORDINGS,
            "timecode_mask_verified": True,
            "human_review": {"sync_visibility_failures": 0, "state_difference_confirmed": 80},
        }

    def test_missing_diagnostic_recording_blocks_training(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            report = self._report()
            report["diagnostic_missing"] = ["rec-missing"]
            report["diagnostic_complete"] = True
            (cache / "quality_report.json").write_text(json.dumps(report))
            decision = quality_gate(cache)
            self.assertFalse(decision["training_allowed"])

    def test_omitted_diagnostic_fields_block_training(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            report = self._report()
            del report["diagnostic_missing"]
            del report["diagnostic_empty"]
            del report["diagnostic_expected"]
            (cache / "quality_report.json").write_text(json.dumps(report))
            decision = quality_gate(cache)
            self.assertFalse(decision["training_allowed"])


class DecodeTest(unittest.TestCase):
    def test_frame_index_uses_file_pts_not_smpte(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mkv"
            command = [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=s=32x32:r=10:d=0.8",
                "-vf",
                "geq=r='N*30':g='10':b='10',setpts=PTS+2/TB,format=rgb24",
                "-frames:v",
                "8",
                "-c:v",
                "ffv1",
                "-metadata",
                "timecode=01:00:00:00",
                str(path),
            ]
            subprocess.run(command, check=True)
            stream, width, height = open_video(path)
            self.assertAlmostEqual(stream.smpte_start, 3600.0)
            self.assertAlmostEqual(file_timestamp(stream, 3), 2.3)
            self.assertAlmostEqual(float(common_times(stream)[3]), 3600.3)
            image = decode_indices(path, {3}, width, height)[3]
            self.assertEqual(image.shape, (224, 224, 3))
            self.assertAlmostEqual(float(image[..., 0].mean()), 90.0)
            sought = subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", "3600.300000", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                capture_output=True,
            )
            self.assertEqual(sought.stdout, b"")


class SyncDiagnosisTest(unittest.TestCase):
    def test_container_timecode_is_reported_without_declaring_sync(self):
        empty = container_signals({"format": {"tags": {}}, "streams": []})
        self.assertFalse(empty["container_smpte_present"])
        self.assertFalse(empty["sync_verified"])
        self.assertFalse(empty["start_pts_equated"])
        tagged = container_signals({"format": {"tags": {"TIMECODE": "01:00:00:00"}}, "streams": []})
        self.assertTrue(tagged["container_smpte_present"])
        self.assertFalse(tagged["sync_verified"])
        tmcd = container_signals({"streams": [{"codec_name": "tmcd", "codec_tag_string": "tmcd", "codec_type": "data"}]})
        self.assertTrue(tmcd["container_smpte_present"])
        self.assertFalse(tmcd["sync_verified"])

    def test_overlay_hint_does_not_accept_a_changing_center(self):
        self.assertEqual(overlay_hint({"top_left": 12.0, "top_right": 0.0, "bottom_left": 0.0, "bottom_right": 0.0, "center": 1.0}), "top_left")
        self.assertIsNone(overlay_hint({"top_left": 12.0, "top_right": 0.0, "bottom_left": 0.0, "bottom_right": 0.0, "center": 10.0}))

    def test_different_start_pts_are_not_treated_as_one_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recording = "rec"
            video_dir = root / "videos" / "recordings" / recording
            video_dir.mkdir(parents=True)
            offsets = (0, 1.5, 3.0)
            for camera, offset in zip(CAMERAS, offsets):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=gray:s=32x32:r=10:d=2",
                        "-vf",
                        f"setpts=PTS+{offset}/TB,format=rgb24",
                        "-frames:v",
                        "20",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(video_dir / camera),
                    ],
                    check=True,
                )
            payload = diagnose_recording(root / "videos", recording, root / "out")
            self.assertFalse(payload["sync_verified"])
            self.assertFalse(payload["shared_clock_assumed"])
            self.assertFalse(payload["start_pts_equated"])
            self.assertFalse(payload["container_smpte_present"])
            self.assertGreater(payload["start_time_span"], 1.0)
            self.assertTrue((root / "out" / "sync_diagnosis.json").exists())
            self.assertTrue(any((root / "out" / "crops").glob("*.png")))


if __name__ == "__main__":
    unittest.main()
