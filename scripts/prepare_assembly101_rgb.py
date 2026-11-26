"""Prepare the locked Assembly101 RGB subset on the machine that has the videos.

The source MP4s stay on the external drive. This writes only the selected 224
frames, the triplet index, and the quality report. It does not train.

FFmpeg seeks by each file's PTS. The SMPTE clock is only the shared timeline
used to choose corresponding frames. Width, height, timecode, and PTS are
probed once per file. One recording can be repeated after an interruption
without scanning recordings that already finished.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.assembly101 import (  # noqa: E402
    CAMERAS,
    CUT_STEP,
    DIAGNOSTIC_PER_RECORDING,
    DIAGNOSTIC_RECORDINGS,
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
    diagnostic_coverage,
    exact_duplicate,
    file_timestamp,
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
SCAN_VERSION = 2
STALE_BLOCK_REASONS = frozenset({"missing SMPTE timecode"})


class StableVideoError(RuntimeError):
    """The file itself cannot supply this recording. Safe to resume past it."""


class SyncSignalError(RuntimeError):
    """No shared clock was found. This must not be cached as a finished block."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timecode_from_tags(tags: dict) -> str | None:
    for key, value in tags.items():
        if "timecode" in key.lower() and value:
            return str(value)
    return None


def probe_header(path: Path) -> tuple[str, int, int]:
    """One ffprobe for timecode and size. Timecode may sit on a data stream."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format_tags:stream=codec_type,width,height:stream_tags",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    timecode = _timecode_from_tags(payload.get("format", {}).get("tags") or {})
    width = height = None
    for stream in payload.get("streams") or []:
        if timecode is None:
            timecode = _timecode_from_tags(stream.get("tags") or {})
        if stream.get("codec_type") == "video" and stream.get("width") and stream.get("height"):
            width = int(stream["width"])
            height = int(stream["height"])
    if timecode is None:
        raise SyncSignalError("missing SMPTE timecode")
    if width is None or height is None:
        raise StableVideoError("missing video dimensions")
    return timecode, width, height


def probe_pts(path: Path) -> np.ndarray:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time",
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
        raise StableVideoError(f"{path.name} has no video PTS")
    return np.asarray(values, dtype=np.float64)


def open_video(path: Path) -> tuple[Stream, int, int]:
    text, width, height = probe_header(path)
    pts = probe_pts(path)
    return Stream(pts=pts, smpte_start=smpte_seconds(text)), width, height


def model_frame(frame: np.ndarray) -> np.ndarray:
    left, top, side = center_square(frame.shape[1], frame.shape[0])
    square = np.ascontiguousarray(frame[top : top + side, left : left + side])
    image = Image.fromarray(square).resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def decode_indices(path: Path, indices: set[int] | list[int], width: int, height: int) -> dict[int, np.ndarray]:
    """Read the requested frame numbers in one FFmpeg pass. Indices are PTS order."""
    wanted = sorted({int(index) for index in indices})
    if not wanted:
        return {}
    expression = "+".join(f"eq(n\\,{index})" for index in wanted)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write(f"select={expression}\n")
        script = Path(handle.name)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-filter_script:v",
        str(script),
        "-vsync",
        "0",
        "-frames:v",
        str(len(wanted)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors: list[bytes] = []

    def drain() -> None:
        assert process.stderr is not None
        errors.append(process.stderr.read())

    thread = threading.Thread(target=drain)
    thread.start()
    images: dict[int, np.ndarray] = {}
    frame_bytes = width * height * 3
    assert process.stdout is not None
    try:
        for index in wanted:
            raw = process.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                raise RuntimeError(f"ffmpeg returned {len(raw)} bytes for frame {index} of {path.name}")
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            images[index] = model_frame(frame)
        leftover = process.stdout.read(1)
        if leftover:
            raise RuntimeError(f"ffmpeg returned extra pixels for {path.name}")
    finally:
        process.stdout.close()
        thread.join()
        if process.stderr is not None:
            process.stderr.close()
        script.unlink(missing_ok=True)
    if process.wait() != 0:
        detail = b"".join(errors).decode(errors="replace").strip()
        raise RuntimeError(detail or f"ffmpeg failed on {path.name}")
    return images


def probe_timeline(path: Path) -> tuple[np.ndarray, list[int]]:
    """Presentation timestamps, and the frame indexes of keyframes, from one packet read."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,flags",
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        text = line.strip()
        if not text or "," not in text:
            continue
        pts_text, flags = text.rsplit(",", 1)
        pts_text = pts_text.strip().strip(",")
        if not pts_text or pts_text == "N/A":
            continue
        rows.append((float(pts_text), "K" in flags))
    if len(rows) < 2:
        raise RuntimeError(f"{path.name} has no video packets")
    rows.sort(key=lambda item: item[0])
    pts = np.asarray([item[0] for item in rows], dtype=np.float64)
    if np.any(np.diff(pts) <= 0):
        raise RuntimeError(f"{path.name} packet timestamps are not strictly increasing after sorting")
    keys = [index for index, item in enumerate(rows) if item[1]]
    if not keys or keys[0] != 0:
        keys = [0, *keys]
    return pts, keys


def group_by_keyframe(indices: list[int], key_indices: list[int]) -> dict[int, list[int]]:
    """Group frame indexes by the keyframe a seek must land on."""
    groups: dict[int, list[int]] = {}
    for index in sorted({int(item) for item in indices}):
        position = bisect.bisect_right(key_indices, index) - 1
        start = key_indices[position if position >= 0 else 0]
        groups.setdefault(start, []).append(index)
    return groups


def decode_indices_sparse(path: Path, indices: set[int] | list[int], width: int, height: int) -> dict[int, np.ndarray]:
    """Read only the keyframe groups that contain the requested frames.

    The 224 result matches decode_indices. A group that does not come back intact
    falls back to that full pass for the whole request.
    """
    wanted = sorted({int(index) for index in indices})
    if not wanted:
        return {}
    pts, keys = probe_timeline(path)
    if wanted[-1] >= len(pts):
        raise RuntimeError(f"{path.name} has no frame {wanted[-1]}")
    groups = group_by_keyframe(wanted, keys)
    left, top, side = center_square(width, height)
    frame_bytes = side * side * 3

    def read_group(start: int) -> dict[int, np.ndarray]:
        local = groups[start]
        expression = "+".join(f"eq(n\\,{index - start})" for index in local)
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{float(pts[start]):.6f}",
            "-i",
            str(path),
            "-vf",
            f"select={expression},crop={side}:{side}:{left}:{top}",
            "-vsync",
            "0",
            "-frames:v",
            str(len(local)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        result = subprocess.run(command, capture_output=True)
        if result.returncode != 0 or len(result.stdout) != frame_bytes * len(local):
            raise RuntimeError(result.stderr.decode(errors="replace")[-200:])
        images = {}
        for offset, index in enumerate(local):
            raw = result.stdout[offset * frame_bytes : (offset + 1) * frame_bytes]
            square = np.frombuffer(raw, dtype=np.uint8).reshape(side, side, 3)
            images[index] = model_frame(square)
        return images

    try:
        images = {}
        with ThreadPoolExecutor(max_workers=min(8, len(groups))) as pool:
            for part in pool.map(read_group, list(groups)):
                images.update(part)
    except RuntimeError:
        return decode_indices(path, wanted, width, height)
    if sorted(images) != wanted:
        return decode_indices(path, wanted, width, height)
    return images


def plan_recording(recording: str, clocks: list[np.ndarray]) -> tuple[list[dict], list[set[int]], float, float]:
    """Timing decisions only. Pixel checks happen after the frames are decoded."""
    start = max(float(clock[0]) for clock in clocks)
    end = min(float(clock[-1]) for clock in clocks)
    if end <= start:
        raise StableVideoError("the cameras have no common time overlap")
    intervals = [frame_interval(clock) for clock in clocks]
    planned = []
    needed: list[set[int]] = [set(), set(), set()]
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
        future_index, _future_error = nearest_frame(clocks[pair[0]], target_negative)
        cut: list[int] = []
        cursor = float(second)
        step = CUT_STEP if sign > 0 else -CUT_STEP
        while (sign > 0 and cursor < target_negative) or (sign < 0 and cursor > target_negative):
            cut.append(nearest_frame(clocks[pair[1]], cursor)[0])
            cursor += step
        planned.append(
            {
                "t": int(second),
                "stratum": stratum,
                "pair": pair,
                "sign": sign,
                "picks": picks,
                "future": future_index,
                "cut": cut,
            }
        )
        needed[pair[0]].update((picks[0], future_index))
        needed[pair[1]].update((picks[1], picks[2], *cut))
    return planned, needed, start, end


def accept_planned(planned: list[dict], images: list[dict[int, np.ndarray]]) -> dict[int, int]:
    eligible = {}
    for item in planned:
        pair = item["pair"]
        frames = [images[pair[0]][item["picks"][0]], images[pair[1]][item["picks"][1]], images[pair[1]][item["picks"][2]]]
        if exact_duplicate(frames):
            continue
        anchor_future = images[pair[0]][item["future"]]
        samples = [roi64(images[pair[1]][index]) for index in item["cut"]]
        if crosses_cut(samples):
            continue
        if not state_changed(roi64(frames[0]), roi64(anchor_future), roi64(frames[1]), roi64(frames[2])):
            continue
        eligible[item["t"]] = item["stratum"]
    return eligible


def clock_check(streams: list[Stream], clocks: list[np.ndarray]) -> list[dict]:
    rows = []
    for camera, stream, clock in zip(range(3), streams, clocks):
        rows.append(
            {
                "camera": camera,
                "frame": 0,
                "smpte": float(clock[0]),
                "file_pts": file_timestamp(stream, 0),
            }
        )
    return rows


def partial_paths(cache: Path, recording: str) -> tuple[Path, Path]:
    folder = cache / "partial"
    return folder / f"{recording}.json", folder / f"{recording}.npz"


def partial_is_reusable(saved: dict, files: dict, scan_version: int = SCAN_VERSION) -> bool:
    if saved.get("reason") in STALE_BLOCK_REASONS:
        return False
    if saved.get("scan_version") != scan_version or saved.get("status") not in {"ready", "blocked"}:
        return False
    saved_sha = saved.get("sha256") or {}
    saved_bytes = saved.get("bytes") or {}
    for camera, row in files.items():
        if saved_sha.get(camera) != row["sha256"] or saved_bytes.get(camera) != row["bytes"]:
            return False
    return True


def load_partial(cache: Path, recording: str, files: dict) -> dict | None:
    json_path, npz_path = partial_paths(cache, recording)
    if not json_path.exists():
        return None
    saved = json.loads(json_path.read_text())
    if not partial_is_reusable(saved, files):
        stale = json_path.with_name(json_path.stem + ".stale.json")
        json_path.replace(stale)
        npz_path.unlink(missing_ok=True)
        return None
    if saved["status"] == "blocked":
        return saved
    if not npz_path.exists():
        return None
    with np.load(npz_path) as data:
        saved["pts"] = [np.asarray(data["pts0"], dtype=np.float64), np.asarray(data["pts1"], dtype=np.float64), np.asarray(data["pts2"], dtype=np.float64)]
    saved["eligible"] = {int(second): int(stratum) for second, stratum in saved["eligible"].items()}
    return saved


def save_partial(cache: Path, payload: dict) -> None:
    json_path, npz_path = partial_paths(cache, payload["recording"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    stored = {key: value for key, value in payload.items() if key != "pts"}
    stored["eligible"] = {str(second): int(stratum) for second, stratum in payload.get("eligible", {}).items()}
    if payload["status"] == "ready":
        temporary = npz_path.with_name(npz_path.stem + ".tmp.npz")
        np.savez(temporary, pts0=payload["pts"][0], pts1=payload["pts"][1], pts2=payload["pts"][2])
        temporary.replace(npz_path)
    text_path = json_path.with_suffix(".json.tmp")
    text_path.write_text(json.dumps(stored) + "\n")
    text_path.replace(json_path)


def verify_sources(paths: dict[str, Path], files: dict) -> dict[str, str]:
    digests = {}
    for camera, row in files.items():
        file_path = paths[camera]
        if not file_path.exists() or file_path.stat().st_size != row["bytes"]:
            raise SystemExit(f"video does not match the manifest: {file_path}")
        digest = sha256_file(file_path)
        if digest != row["sha256"]:
            raise SystemExit(f"video does not match the manifest: {file_path}")
        digests[camera] = digest
    return digests


def scan_recording(recording: str, record: dict, videos: Path) -> dict:
    paths = {camera: videos / "recordings" / recording / camera for camera in CAMERAS}
    for camera in CAMERAS:
        probe_header(paths[camera])
    digests = verify_sources(paths, record["files"])
    streams = []
    widths = []
    heights = []
    for camera in CAMERAS:
        stream, width, height = open_video(paths[camera])
        streams.append(stream)
        widths.append(width)
        heights.append(height)
    clocks = [common_times(stream) for stream in streams]
    planned, needed, start, end = plan_recording(recording, clocks)
    for camera in range(3):
        needed[camera].add(0)
    images = [decode_indices(paths[CAMERAS[camera]], needed[camera], widths[camera], heights[camera]) for camera in range(3)]
    eligible = accept_planned(planned, images)
    return {
        "scan_version": SCAN_VERSION,
        "status": "ready",
        "recording": recording,
        "role": record["role"],
        "sha256": digests,
        "bytes": {camera: record["files"][camera]["bytes"] for camera in CAMERAS},
        "smpte_start": [stream.smpte_start for stream in streams],
        "width": widths,
        "height": heights,
        "pts": [stream.pts for stream in streams],
        "eligible": eligible,
        "start": start,
        "end": end,
        "ffmpeg_calls": 3,
        "clock_check": clock_check(streams, clocks),
        "check_frame_shape": list(images[0][0].shape),
    }


def clocks_from_partial(saved: dict) -> list[np.ndarray]:
    return [common_times(Stream(pts=pts, smpte_start=float(start))) for pts, start in zip(saved["pts"], saved["smpte_start"])]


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


def extract_selected(videos: Path, cache: Path, recordings: dict, fit_rows: list[dict], diagnostic: dict, scanned: dict[str, dict]) -> int:
    """Second pass: store only the selected 224 frames, one FFmpeg pass per camera."""
    entries = [("fit", row) for row in fit_rows]
    for name, rows in diagnostic["recordings"].items():
        for row in rows:
            entries.append(("diagnostic", row))
    count = len(entries) * 3 + min(100, len(fit_rows))
    frames = np.lib.format.open_memmap(cache / "frames.npy", mode="w+", dtype=np.uint8, shape=(count, 224, 224, 3))
    plans = []
    needed: dict[str, list[set[int]]] = {}
    cursor = 0
    for split, row in entries:
        clocks = clocks_from_partial(scanned[row["recording"]])
        pair, sign = pair_and_sign(row["stratum"])
        targets = (float(row["t"]), float(row["t"]), float(row["t"] + sign * NEGATIVE_SHIFT))
        cameras = (pair[0], pair[1], pair[1])
        picks = []
        slots = []
        for camera_index, target in zip(cameras, targets):
            frame_index, _error = nearest_frame(clocks[camera_index], target)
            picks.append(frame_index)
            slots.append(cursor)
            needed.setdefault(row["recording"], [set(), set(), set()])[camera_index].add(frame_index)
            cursor += 1
        plans.append({"split": split, "row": row, "picks": picks, "slots": slots, "cameras": cameras})
    for row in fit_rows[:100]:
        clocks = clocks_from_partial(scanned[row["recording"]])
        pair, sign = pair_and_sign(row["stratum"])
        frame_index, _error = nearest_frame(clocks[pair[0]], float(row["t"] + sign * NEGATIVE_SHIFT))
        needed.setdefault(row["recording"], [set(), set(), set()])[pair[0]].add(frame_index)
        plans.append({"split": "review", "row": row, "picks": [frame_index], "slots": [cursor], "cameras": (pair[0],)})
        cursor += 1
    grouped_plans: dict[str, list[dict]] = {}
    for plan in plans:
        grouped_plans.setdefault(plan["row"]["recording"], []).append(plan)
    for name, group in grouped_plans.items():
        meta = scanned[name]
        paths = {camera: videos / "recordings" / name / camera for camera in CAMERAS}
        per_camera = needed[name]
        decoded = [
            decode_indices(paths[CAMERAS[camera]], per_camera[camera], int(meta["width"][camera]), int(meta["height"][camera]))
            for camera in range(3)
        ]
        for plan in group:
            for camera_index, frame_index, slot in zip(plan["cameras"], plan["picks"], plan["slots"]):
                frames[slot] = decoded[camera_index][frame_index]
    index = []
    for plan in plans:
        row = plan["row"]
        if plan["split"] == "review":
            index.append({"split": "review", "recording": row["recording"], "t": row["t"], "frames": plan["slots"]})
            continue
        index.append(
            {
                "split": plan["split"],
                "recording": row["recording"],
                "t": row["t"],
                "stratum": row["stratum"],
                "frames": plan["slots"],
                "role": recordings[row["recording"]]["role"],
            }
        )
    frames.flush()
    (cache / "frame_index.json").write_text(json.dumps(index) + "\n")
    return cursor


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the locked Assembly101 subset from local videos.")
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--recording", default=None, help="Scan one recording, then stop before the full selection.")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    recordings = grouped(manifest)
    names = list(recordings)
    if args.recording is not None:
        if args.recording not in recordings:
            raise SystemExit(f"recording is not in the locked manifest: {args.recording}")
        names = [args.recording]
    diagnostic_names = [name for name, record in recordings.items() if record["role"] == "diagnostic"]
    if len(diagnostic_names) != DIAGNOSTIC_RECORDINGS:
        raise SystemExit("the manifest does not contain the locked 32 diagnostic recordings")
    blocked = []
    scanned: dict[str, dict] = {}
    resumed = 0
    started = time.perf_counter()
    for name in names:
        record = recordings[name]
        loaded = load_partial(args.cache, name, record["files"])
        if loaded is not None:
            scanned[name] = loaded
            resumed += 1
            if loaded["status"] == "blocked":
                blocked.append({"recording": name, "reason": loaded.get("reason", "blocked on a previous run")})
            continue
        try:
            found = scan_recording(name, record, args.videos)
        except SyncSignalError as exc:
            print(json.dumps({
                "status": "sync_unresolved",
                "recording": name,
                "reason": str(exc),
                "partial_written": False,
                "shared_clock_assumed": False,
                "next": "scripts/diagnose_assembly101_sync.py",
            }))
            raise SystemExit(2)
        except StableVideoError as exc:
            payload = {
                "scan_version": SCAN_VERSION,
                "status": "blocked",
                "recording": name,
                "role": record["role"],
                "sha256": {camera: record["files"][camera]["sha256"] for camera in CAMERAS},
                "bytes": {camera: record["files"][camera]["bytes"] for camera in CAMERAS},
                "eligible": {},
                "reason": str(exc),
            }
            save_partial(args.cache, payload)
            scanned[name] = payload
            blocked.append({"recording": name, "reason": str(exc)})
            continue
        save_partial(args.cache, found)
        scanned[name] = found
    elapsed = time.perf_counter() - started
    if args.recording is not None:
        saved = scanned[args.recording]
        pilot = {
            "recording": args.recording,
            "role": recordings[args.recording]["role"],
            "status": saved["status"],
            "resumed": resumed == 1,
            "seconds": elapsed,
            "eligible": len(saved.get("eligible") or {}),
            "ffmpeg_calls": saved.get("ffmpeg_calls", 0),
            "clock_check": saved.get("clock_check"),
            "check_frame_shape": saved.get("check_frame_shape"),
            "reason": saved.get("reason"),
        }
        args.cache.mkdir(parents=True, exist_ok=True)
        (args.cache / "pilot_report.json").write_text(json.dumps(pilot, indent=2) + "\n")
        print(json.dumps(pilot))
        return
    eligible = {"fit": {}, "diagnostic": {}}
    for name, saved in scanned.items():
        if saved["status"] == "ready":
            eligible[saved["role"]][name] = saved["eligible"]
    fit = select_times(eligible["fit"], FIT_QUOTA)
    diagnostic = diagnostic_coverage(diagnostic_names, eligible["diagnostic"])
    report = {
        "revision": REVISION,
        "training_allowed": False,
        "fit_complete": fit["complete"],
        "fit_selected": len(fit["selected"]),
        "diagnostic_complete": diagnostic["complete"],
        "diagnostic_empty": diagnostic["empty"],
        "diagnostic_missing": diagnostic["missing"],
        "diagnostic_expected": DIAGNOSTIC_RECORDINGS,
        "blocked_recordings": blocked,
        "resumed_recordings": resumed,
        "timecode_mask_verified": False,
        "human_review": {"sync_visibility_failures": None, "state_difference_confirmed": None, "passed": False},
        "unverified_without_this_run": list(UNVERIFIED_WITHOUT_VIDEO),
        "cache_bytes_if_complete": cache_bytes(),
        "diagnostic_cap": DIAGNOSTIC_PER_RECORDING,
    }
    args.cache.mkdir(parents=True, exist_ok=True)
    if fit["complete"] and diagnostic["complete"]:
        written = extract_selected(args.videos, args.cache, recordings, fit["selected"], diagnostic, scanned)
        review = [{"recording": row["recording"], "t": row["t"], "stratum": row["stratum"]} for row in fit["selected"][:100]]
        (args.cache / "human_review_sheet.json").write_text(json.dumps({"triplets": review, "sync_visibility_failures_max": 5, "state_difference_confirmed_min": 80}, indent=2) + "\n")
        report["frames_written"] = written
    else:
        report["frames_written"] = 0
        report["stop_reason"] = "fit quota or diagnostic coverage was not met; partial frames were not kept"
    (args.cache / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.cache / "fit_selection.json").write_text(json.dumps(fit, indent=2) + "\n")
    (args.cache / "diagnostic_selection.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    print(json.dumps({"training_allowed": False, "fit_selected": report["fit_selected"], "blocked": len(blocked), "resumed": resumed}))


if __name__ == "__main__":
    main()
