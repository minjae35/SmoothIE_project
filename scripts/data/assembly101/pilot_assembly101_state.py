"""One-recording check for positive pairs taken from a held object state.

The half-frame result is left as it is. This writes stable_state_pilot.json and
does not start preprocessing or training.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from measure_assembly101_visual_sync import (  # noqa: E402
    ESTIMATE,
    MAX_LAG_SECONDS,
    VALIDATE,
    WINDOW,
    correlate_lag,
    frame_energies,
    place_on_grid,
    probe_size,
    refine_peak,
    window_starts,
)
from smoothie.data.assembly101 import CAMERAS, CUT_STEP, center_square, frame_interval, view_window  # noqa: E402
from smoothie.data.assembly101_state import (  # noqa: E402
    ambiguity_seconds,
    clock_from_state_windows,
    correspondence_ranges,
    triplet_candidates,
    triplet_frame_indices,
)

RECORDING = "nusar-2021_action_both_9011-b08c_9011_user_id_2021-02-01_154736"
PRIOR_PRECISE_SYNC = {
    "preserved": True,
    "meets_existing_timing_rule": False,
    "C10119_held_out_max_ms": 65.92,
    "C10395": "motion-energy estimate failed",
    "note": "Reported from the earlier pilot. This script does not rewrite that result.",
}


def probe_presentation_pts(path: Path) -> np.ndarray:
    """Packet timestamps sorted into presentation order.

    Stored packets are not in display order when the file has B-frames.
    Sorting them matches the order ffmpeg writes decoded frames. A one-second
    sample of this recording matched the frame timestamps exactly.
    """
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    values = []
    for line in result.stdout.splitlines():
        text = line.strip().strip(",")
        if text and text != "N/A":
            values.append(float(text))
    if len(values) < 2:
        raise RuntimeError(f"{path.name} has no packet timestamps")
    pts = np.asarray(sorted(values), dtype=np.float64)
    if np.any(np.diff(pts) <= 0):
        raise RuntimeError(f"{path.name} packet timestamps are not strictly increasing after sorting")
    return pts


def select_hwaccel(listed: set[str], pixels_match: bool) -> list[str]:
    """Mac VideoToolbox is used only when a short clip matches the software decoder."""
    if "videotoolbox" in listed and pixels_match:
        return ["-hwaccel", "videotoolbox"]
    return []


def ffmpeg_hwaccels() -> set[str]:
    result = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True, check=False)
    return {line.strip() for line in result.stdout.splitlines() if line.strip() and "Hardware" not in line}


def videotoolbox_matches(path: Path, frames: int = 30) -> bool:
    """True when the hardware decoder writes the same center frames as software."""
    width, height = probe_size(path)
    left, top, side = center_square(width, height)
    vf = f"crop={side}:{side}:{left}:{top},scale=64:64,format=gray"

    def read(prefix: list[str]) -> bytes | None:
        command = [
            "ffmpeg",
            "-v",
            "error",
            *prefix,
            "-i",
            str(path),
            "-vf",
            vf,
            "-frames:v",
            str(frames),
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ]
        result = subprocess.run(command, capture_output=True)
        if result.returncode != 0 or len(result.stdout) != frames * 64 * 64:
            return None
        return result.stdout

    software = read([])
    hardware = read(["-hwaccel", "videotoolbox"])
    return software is not None and software == hardware


_DECODER_PREFIX: list[str] | None = None


def decoder_prefix(sample: Path) -> list[str]:
    """Pick a decoder once. CUDA is left unused: it did not speed up this filter and is not on a Mac."""
    global _DECODER_PREFIX
    if _DECODER_PREFIX is None:
        listed = ffmpeg_hwaccels()
        matches = videotoolbox_matches(sample) if "videotoolbox" in listed else False
        _DECODER_PREFIX = select_hwaccel(listed, matches)
    return list(_DECODER_PREFIX)


def decode_center(path: Path, width: int, height: int, count: int, prefix: list[str] | None = None, camera: int = 0) -> np.ndarray:
    left, top, side = view_window(camera, width, height)
    command = [
        "ffmpeg",
        "-v",
        "error",
        *(prefix or []),
        "-i",
        str(path),
        "-vf",
        f"crop={side}:{side}:{left}:{top},scale=64:64,format=gray",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors: list[bytes] = []

    def drain() -> None:
        assert process.stderr is not None
        errors.append(process.stderr.read())

    thread = threading.Thread(target=drain)
    thread.start()
    assert process.stdout is not None
    raw = process.stdout.read()
    process.stdout.close()
    thread.join()
    if process.stderr is not None:
        process.stderr.close()
    if process.wait() != 0:
        detail = b"".join(errors).decode(errors="replace").strip()
        raise RuntimeError(detail or f"ffmpeg failed on {path.name}")
    frame_bytes = 64 * 64
    if len(raw) != frame_bytes * count:
        raise RuntimeError(f"{path.name} decoded {len(raw) // frame_bytes} frames, expected {count}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, 64, 64).copy()


def sample_rois(frames: np.ndarray, pts: np.ndarray, times: np.ndarray) -> list[np.ndarray | None]:
    rois: list[np.ndarray | None] = []
    for moment in times:
        index = int(np.searchsorted(pts, moment))
        choices = [item for item in (index - 1, index) if 0 <= item < len(pts)]
        if not choices:
            rois.append(None)
            continue
        best = min(choices, key=lambda item: abs(float(pts[item]) - float(moment)))
        if abs(float(pts[best]) - float(moment)) > CUT_STEP / 2:
            rois.append(None)
            continue
        rois.append(frames[best].astype(np.float64) / 255.0)
    return rois


def state_rows(reference: np.ndarray, other: np.ndarray, interval: float, span: tuple[float, float]) -> list[dict]:
    """Best lag in each window, plus how far a nearly equal peak sits."""
    max_lag = int(round(MAX_LAG_SECONDS / interval))
    rows = []
    for start in window_starts(span[0], span[1], WINDOW):
        first = int(np.round(start / interval))
        last = min(int(np.round((start + WINDOW) / interval)), len(reference))
        if last - first <= 2 * max_lag + 8:
            continue
        lags, scores = correlate_lag(reference[first:last], other[first:last], max_lag)
        found = refine_peak(lags, scores)
        rows.append(
            {
                "center": start + WINDOW / 2.0,
                "offset_seconds": None if found["offset_frames"] is None else float(found["offset_frames"]) * interval,
                "peak": found["peak"],
                "saturated": bool(found["saturated"]),
                "ambiguity_seconds": ambiguity_seconds(lags, scores, interval),
            }
        )
    return rows


def duration_summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "median_seconds": None, "max_seconds": None, "total_seconds": 0.0}
    return {
        "count": int(array.size),
        "median_seconds": float(np.median(array)),
        "max_seconds": float(np.max(array)),
        "total_seconds": float(np.sum(array)),
    }


def _unusable_scan(recording: str, loaded: list[dict], elapsed: float) -> dict:
    """A recording that cannot support the held-out correspondence contributes no triplets."""
    return {
        "recording": recording,
        "time_axis": "each camera's own PTS, shifted by the measured correspondence",
        "correspondence_spread_is_sync_error_bound": False,
        "prior_precise_sync": PRIOR_PRECISE_SYNC,
        "remeasured_correspondence": [],
        "estimate_range": list(ESTIMATE),
        "validation_range": list(VALIDATE),
        "sample_step_seconds": CUT_STEP,
        "stable_runs": [{"count": 0, "median_seconds": None, "max_seconds": None, "total_seconds": 0.0} for _ in loaded],
        "cameras_without_correspondence": [item["camera"] for item in loaded],
        "selected_triplets": 0,
        "strata_with_a_triplet": [],
        "rejected_cross_state": 0,
        "rejected_negative": 0,
        "rejected_duplicate": 0,
        "skipped_no_correspondence": 0,
        "triplets": [],
        "width": [item["width"] for item in loaded],
        "height": [item["height"] for item in loaded],
        "decode_seconds": [],
        "elapsed_seconds": elapsed,
        "training_allowed": False,
        "meets_existing_timing_rule": False,
    }


def scan_recording(videos: Path, recording: str, log=None) -> dict:
    """Scan one recording. The correspondence spread is not a bound on the true sync error."""

    def say(message: str) -> None:
        if log is not None:
            log(message)

    started = time.perf_counter()
    folder = videos / "recordings" / recording

    def load_camera(camera: str) -> dict:
        path = folder / camera
        if not path.exists():
            raise SystemExit(f"video is missing: {path}")
        width, height = probe_size(path)
        pts = probe_presentation_pts(path)
        if len(pts) >= 2 and np.any(np.diff(pts) <= 0):
            raise SystemExit(f"PTS is not strictly increasing: {path}")
        return {
            "camera": camera,
            "path": path,
            "width": width,
            "height": height,
            "pts": pts,
            "interval": frame_interval(pts) if len(pts) >= 2 else float("nan"),
        }

    say("reading timestamps")
    with ThreadPoolExecutor(max_workers=len(CAMERAS)) as pool:
        loaded = list(pool.map(load_camera, CAMERAS))
    if any(len(item["pts"]) < 2 for item in loaded):
        return _unusable_scan(recording, loaded, time.perf_counter() - started)
    interval = min(item["interval"] for item in loaded)
    if not np.isfinite(interval) or interval <= 0:
        return _unusable_scan(recording, loaded, time.perf_counter() - started)
    end = min(float(item["pts"][-1]) for item in loaded)
    chosen_ranges = correspondence_ranges(end)
    if chosen_ranges is None:
        skipped = _unusable_scan(recording, loaded, time.perf_counter() - started)
        skipped["estimate_range"] = None
        skipped["validation_range"] = None
        return skipped
    times = np.arange(0.0, end, CUT_STEP)
    prefix = decoder_prefix(loaded[0]["path"])

    def decode_camera(item: dict) -> tuple[np.ndarray, list[np.ndarray | None], float]:
        decode_started = time.perf_counter()
        frames = decode_center(item["path"], item["width"], item["height"], len(item["pts"]), prefix, CAMERAS.index(item["camera"]))
        energy = np.full(len(item["pts"]), np.nan)
        energy[1:] = frame_energies(frames)
        steps = int(np.floor(float(item["pts"][-1]) / interval)) + 1
        motion = place_on_grid(item["pts"], energy, interval, steps)
        roi = sample_rois(frames, item["pts"], times)
        return motion, roi, time.perf_counter() - decode_started

    say("decoding three cameras")
    with ThreadPoolExecutor(max_workers=len(CAMERAS)) as pool:
        decoded = list(pool.map(decode_camera, loaded))
    motions = [item[0] for item in decoded]
    rois = [item[1] for item in decoded]
    decode_seconds = [item[2] for item in decoded]
    length = min(len(series) for series in motions)
    clocks: list[dict | None] = [{"intercept": 0.0, "slope": 0.0, "uncertainty": 0.0, "excluded": []}, None, None]
    measured_pairs = []
    for index, item in enumerate(loaded[1:], start=1):
        say(f"measuring correspondence {item['camera']}")
        if chosen_ranges is None:
            estimate_rows = []
            held_rows = []
        else:
            estimate_rows = state_rows(motions[0][:length], motions[index][:length], interval, chosen_ranges[0])
            held_rows = state_rows(motions[0][:length], motions[index][:length], interval, chosen_ranges[1])
        clock = clock_from_state_windows(estimate_rows, held_rows)
        if clock is not None:
            clocks[index] = clock
        measured_pairs.append(
            {
                "camera": item["camera"],
                "reference": loaded[0]["camera"],
                "correspondence_spread_seconds": None if clock is None else clock["uncertainty"],
                "correspondence_spread_is_sync_error_bound": False,
                "meets_existing_timing_rule": False,
                "state_offset_seconds": None if clock is None else clock["intercept"],
                "state_drift_seconds_per_second": None if clock is None else clock["slope"],
                "state_excluded_ranges": [] if clock is None else clock["excluded"],
            }
        )
    say("selecting state pairs")
    result = triplet_candidates(recording, times, rois, clocks)
    pts = [item["pts"] for item in loaded]
    triplets = []
    for item in result["selected"]:
        stored = dict(item)
        stored.update(triplet_frame_indices(item, pts))
        triplets.append(stored)
    elapsed = time.perf_counter() - started
    missing = [item["camera"] for item, clock in zip(loaded, clocks) if clock is None]
    return {
        "recording": recording,
        "time_axis": "each camera's own PTS, shifted by the measured correspondence",
        "correspondence_spread_is_sync_error_bound": False,
        "prior_precise_sync": PRIOR_PRECISE_SYNC,
        "remeasured_correspondence": measured_pairs,
        "estimate_range": None if chosen_ranges is None else list(chosen_ranges[0]),
        "validation_range": None if chosen_ranges is None else list(chosen_ranges[1]),
        "sample_step_seconds": CUT_STEP,
        "stable_runs": [duration_summary(values) for values in result["run_duration_seconds"]],
        "cameras_without_correspondence": missing,
        "selected_triplets": len(triplets),
        "strata_with_a_triplet": sorted({item["stratum"] for item in triplets}),
        "rejected_cross_state": result["rejected_cross_state"],
        "rejected_negative": result["rejected_negative"],
        "rejected_duplicate": result["rejected_duplicate"],
        "skipped_no_correspondence": result["skipped_no_correspondence"],
        "triplets": triplets,
        "width": [item["width"] for item in loaded],
        "height": [item["height"] for item in loaded],
        "decode_seconds": decode_seconds,
        "elapsed_seconds": elapsed,
        "training_allowed": False,
        "meets_existing_timing_rule": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check state-stable positive pairs on one Assembly101 recording.")
    parser.add_argument("--videos", type=Path, default=Path("/workspace/datasets/assembly101"))
    parser.add_argument("--recording", default=RECORDING)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "smoothie_analysis" / "assembly101_sync")
    args = parser.parse_args()
    payload = scan_recording(args.videos, args.recording, log=lambda message: print(message, flush=True))
    payload["full_dataset_recordings"] = 211
    payload["extrapolated_seconds_if_every_recording_matches_this_one"] = payload["elapsed_seconds"] * 211
    payload["full_preprocess_started"] = False
    payload["pilot_passed"] = bool(payload["triplets"]) and not payload["cameras_without_correspondence"]
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "stable_state_pilot.json"
    stored = dict(payload)
    stored["examples"] = payload["triplets"][:8]
    destination.write_text(json.dumps(stored) + "\n")
    summary = {
        "selected_triplets": payload["selected_triplets"],
        "strata_with_a_triplet": payload["strata_with_a_triplet"],
        "rejected_cross_state": payload["rejected_cross_state"],
        "rejected_negative": payload["rejected_negative"],
        "correspondence_spread_is_sync_error_bound": False,
        "cameras_without_correspondence": payload["cameras_without_correspondence"],
        "pilot_passed": payload["pilot_passed"],
        "elapsed_seconds": payload["elapsed_seconds"],
    }
    print(json.dumps(summary, indent=2))
    print(f"wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
