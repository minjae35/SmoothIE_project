"""Prepare the locked Assembly101 RGB subset on the machine that has the videos.

The source MP4s stay on the external drive. This writes only the selected 224
frames, the triplet index, and the quality report. It does not train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.assembly101 import (  # noqa: E402
    CAMERAS,
    CUT_STEP,
    DIAGNOSTIC_PER_RECORDING,
    FIT_QUOTA,
    NEGATIVE_SHIFT,
    REVISION,
    UNVERIFIED_WITHOUT_VIDEO,
    Stream,
    anchor_times,
    cache_bytes,
    center_square,
    common_times,
    crosses_cut,
    diagnostic_times,
    exact_duplicate,
    frame_interval,
    nearest_frame,
    pair_and_sign,
    roi64,
    select_times,
    smpte_seconds,
    state_changed,
    stratum_of,
    timing_ok,
)

MANIFEST = ROOT / "scripts" / "assembly101_rgb_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_timecode(path: Path) -> str | None:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    tags = json.loads(result.stdout).get("format", {}).get("tags", {})
    for key, value in tags.items():
        if "timecode" in key.lower() and value:
            return str(value)
    return None


def probe_pts(path: Path) -> np.ndarray:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    values = [float(line) for line in result.stdout.splitlines() if line.strip()]
    if len(values) < 2:
        raise RuntimeError(f"{path} has no video PTS")
    return np.asarray(values, dtype=np.float64)


def stream_for(path: Path) -> tuple[Stream, np.ndarray]:
    text = probe_timecode(path)
    if text is None:
        raise RuntimeError("missing SMPTE timecode")
    pts = probe_pts(path)
    return Stream(pts=pts, smpte_start=smpte_seconds(text)), pts


def decode_center(path: Path, pts_time: float) -> np.ndarray:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{pts_time:.6f}", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True,
        capture_output=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    width, height = (int(part) for part in probe.stdout.strip().split(","))
    frame = np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3)
    left, top, side = center_square(width, height)
    square = frame[top : top + side, left : left + side]
    image = Image.fromarray(square).resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if payload["revision"] != REVISION or payload["file_count"] != 633 or payload["recordings"] != 211:
        raise SystemExit("the manifest is not the locked 633-video subset")
    return payload


def grouped(manifest: dict) -> dict[str, dict]:
    recordings = {}
    for row in manifest["files"]:
        recordings.setdefault(row["recording"], {"role": row["role"], "toy_group": row["toy_group"], "files": {}})
        recordings[row["recording"]]["files"][Path(row["path"]).name] = row
    return recordings


def consider_recording(recording: str, paths: dict[str, Path], clocks: list[np.ndarray]) -> dict:
    start = max(float(clock[0]) for clock in clocks)
    end = min(float(clock[-1]) for clock in clocks)
    if end <= start:
        raise RuntimeError("the cameras have no common time overlap")
    intervals = [frame_interval(clock) for clock in clocks]
    eligible = {}
    for second in anchor_times(start, end):
        stratum = stratum_of(recording, second)
        pair, sign = pair_and_sign(stratum)
        target_negative = float(second + sign * NEGATIVE_SHIFT)
        if not (start <= target_negative <= end):
            continue
        picks = []
        errors = []
        for camera_index, target in ((pair[0], float(second)), (pair[1], float(second)), (pair[1], target_negative)):
            index, error = nearest_frame(clocks[camera_index], target)
            picks.append(index)
            errors.append(error)
        interval = min(intervals[pair[0]], intervals[pair[1]])
        positive_gap = float(clocks[pair[0]][picks[0]] - clocks[pair[1]][picks[1]])
        if not timing_ok(errors[0], errors[1], errors[2], positive_gap, interval):
            continue
        frames = [decode_center(paths[CAMERAS[pair[0]]], float(clocks[pair[0]][picks[0]])), decode_center(paths[CAMERAS[pair[1]]], float(clocks[pair[1]][picks[1]])), decode_center(paths[CAMERAS[pair[1]]], float(clocks[pair[1]][picks[2]]))]
        if exact_duplicate(frames):
            continue
        future_sign = sign
        anchor_future = decode_center(paths[CAMERAS[pair[0]]], float(clocks[pair[0]][nearest_frame(clocks[pair[0]], target_negative)[0]]))
        samples = []
        cursor = float(second)
        step = CUT_STEP if future_sign > 0 else -CUT_STEP
        while (future_sign > 0 and cursor < target_negative) or (future_sign < 0 and cursor > target_negative):
            samples.append(roi64(decode_center(paths[CAMERAS[pair[1]]], float(clocks[pair[1]][nearest_frame(clocks[pair[1]], cursor)[0]]))))
            cursor += step
        if crosses_cut(samples):
            continue
        if not state_changed(roi64(frames[0]), roi64(anchor_future), roi64(frames[1]), roi64(frames[2])):
            continue
        eligible[int(second)] = stratum
    return {"eligible": eligible, "start": start, "end": end}


def extract_selected(videos: Path, cache: Path, recordings: dict, fit_rows: list[dict], diagnostic: dict, clocks_of: dict[str, list[np.ndarray]]) -> int:
    """Second pass: store only the selected 224 frames."""
    entries = []
    for row in fit_rows:
        entries.append(("fit", row))
    for name, rows in diagnostic["recordings"].items():
        for row in rows:
            entries.append(("diagnostic", row))
    count = len(entries) * 3 + min(100, len(fit_rows))
    frames = np.lib.format.open_memmap(cache / "frames.npy", mode="w+", dtype=np.uint8, shape=(count, 224, 224, 3))
    index = []
    cursor = 0
    for split, row in entries:
        record = recordings[row["recording"]]
        paths = {camera: videos / "recordings" / row["recording"] / camera for camera in CAMERAS}
        clocks = clocks_of[row["recording"]]
        pair, sign = pair_and_sign(row["stratum"])
        targets = (float(row["t"]), float(row["t"]), float(row["t"] + sign * NEGATIVE_SHIFT))
        cameras = (pair[0], pair[1], pair[1])
        slots = []
        for camera_index, target in zip(cameras, targets):
            frame_index, _error = nearest_frame(clocks[camera_index], target)
            image = decode_center(paths[CAMERAS[camera_index]], float(clocks[camera_index][frame_index]))
            frames[cursor] = image
            slots.append(cursor)
            cursor += 1
        index.append({"split": split, "recording": row["recording"], "t": row["t"], "stratum": row["stratum"], "frames": slots, "role": record["role"]})
    for row in fit_rows[:100]:
        paths = {camera: videos / "recordings" / row["recording"] / camera for camera in CAMERAS}
        clocks = clocks_of[row["recording"]]
        pair, sign = pair_and_sign(row["stratum"])
        target = float(row["t"] + sign * NEGATIVE_SHIFT)
        frame_index, _error = nearest_frame(clocks[pair[0]], target)
        frames[cursor] = decode_center(paths[CAMERAS[pair[0]]], float(clocks[pair[0]][frame_index]))
        index.append({"split": "review", "recording": row["recording"], "t": row["t"], "frames": [cursor]})
        cursor += 1
    frames.flush()
    (cache / "frame_index.json").write_text(json.dumps(index) + "\n")
    return cursor


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the locked Assembly101 subset from local videos.")
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    recordings = grouped(manifest)
    blocked = []
    eligible = {"fit": {}, "diagnostic": {}}
    clocks_of = {}
    for name, record in recordings.items():
        paths = {camera: args.videos / "recordings" / name / camera for camera in CAMERAS}
        for camera, row in record["files"].items():
            file_path = paths[camera]
            if not file_path.exists() or file_path.stat().st_size != row["bytes"] or sha256_file(file_path) != row["sha256"]:
                raise SystemExit(f"video does not match the manifest: {file_path}")
        try:
            clocks = [common_times(stream_for(paths[camera])[0]) for camera in CAMERAS]
            found = consider_recording(name, paths, clocks)
            clocks_of[name] = clocks
        except (RuntimeError, ValueError) as exc:
            blocked.append({"recording": name, "reason": str(exc)})
            continue
        eligible[record["role"]][name] = found["eligible"]
    fit = select_times(eligible["fit"], FIT_QUOTA)
    diagnostic = diagnostic_times(eligible["diagnostic"])
    report = {
        "revision": REVISION,
        "training_allowed": False,
        "fit_complete": fit["complete"],
        "fit_selected": len(fit["selected"]),
        "diagnostic_complete": diagnostic["complete"],
        "diagnostic_empty": diagnostic["empty"],
        "blocked_recordings": blocked,
        "timecode_mask_verified": False,
        "human_review": {"sync_visibility_failures": None, "state_difference_confirmed": None, "passed": False},
        "unverified_without_this_run": list(UNVERIFIED_WITHOUT_VIDEO),
        "cache_bytes_if_complete": cache_bytes(),
        "diagnostic_cap": DIAGNOSTIC_PER_RECORDING,
    }
    report["training_allowed"] = False
    args.cache.mkdir(parents=True, exist_ok=True)
    if fit["complete"] and diagnostic["complete"]:
        written = extract_selected(args.videos, args.cache, recordings, fit["selected"], diagnostic, clocks_of)
        review = [{"recording": row["recording"], "t": row["t"], "stratum": row["stratum"]} for row in fit["selected"][:100]]
        (args.cache / "human_review_sheet.json").write_text(json.dumps({"triplets": review, "sync_visibility_failures_max": 5, "state_difference_confirmed_min": 80}, indent=2) + "\n")
        report["frames_written"] = written
    else:
        report["frames_written"] = 0
        report["stop_reason"] = "fit quota or diagnostic coverage was not met; partial frames were not kept"
    (args.cache / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.cache / "fit_selection.json").write_text(json.dumps(fit, indent=2) + "\n")
    (args.cache / "diagnostic_selection.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    print(json.dumps({"training_allowed": report["training_allowed"], "fit_selected": report["fit_selected"], "blocked": len(blocked)}))


if __name__ == "__main__":
    main()
