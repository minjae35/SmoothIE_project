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

from prepare_assembly101_rgb import (  # noqa: E402
    SCAN_VERSION,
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

    def test_blocked_recording_stays_blocked(self):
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
                "reason": "missing SMPTE timecode",
            }
            save_partial(cache, payload)
            loaded = load_partial(cache, "rec", _files())
            self.assertEqual(loaded["status"], "blocked")
            self.assertNotIn("pts", loaded)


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


if __name__ == "__main__":
    unittest.main()
