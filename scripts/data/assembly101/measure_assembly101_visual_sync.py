"""Measure one recording's visual sync without relaxing the half-frame rule.

The center square's motion energy is the signal. Hands and the toy occupy
that square, and the same movement does not point the same way in each
camera, so optical-flow vectors are not matched across views. Flow magnitude
would repeat this frame-difference energy.

An offset and a slow drift are fit only on the estimate range. The validation
range is disjoint even after the lag margin, and the existing half-interval
rule decides whether those held-out residuals are acceptable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_assembly101_rgb import probe_pts  # noqa: E402
from smoothie.data.assembly101 import CAMERAS, center_square, frame_interval, within_half_interval  # noqa: E402

ESTIMATE = (30.0, 150.0)
VALIDATE = (240.0, 360.0)
WINDOW = 8.0
MAX_LAG_SECONDS = 2.0
ANALYSIS_SIZE = 64
APPEARANCE_LAGS = (-4, -2, -1, 0, 1, 2, 4)
APPEARANCE_SIZE = 160


def ranges_do_not_leak(estimate: tuple[float, float], validate: tuple[float, float], margin: float) -> bool:
    spans = sorted(((estimate[0] - margin, estimate[1] + margin), (validate[0] - margin, validate[1] + margin)))
    return spans[0][1] <= spans[1][0]


def window_starts(start: float, end: float, window: float) -> list[float]:
    starts = []
    cursor = start
    while cursor + window <= end + 1e-9:
        starts.append(cursor)
        cursor += window
    return starts


def delay(signal: np.ndarray, lag_frames: float) -> np.ndarray:
    """Move events later by lag_frames. delay(signal, 4)[t] matches signal[t - 4]."""
    position = np.arange(len(signal), dtype=np.float64)
    return np.interp(position - lag_frames, position, np.asarray(signal, dtype=np.float64), left=0.0, right=0.0)


def correlate_lag(reference: np.ndarray, other: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Score lag L where other[t + L] is compared with reference[t]."""
    reference = np.asarray(reference, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    if len(reference) != len(other):
        raise ValueError("motion series must share one time index")
    lags = np.arange(-max_lag, max_lag + 1)
    scores = np.full(len(lags), np.nan)
    for index, lag in enumerate(lags):
        if lag >= 0:
            left = reference[: len(reference) - lag] if lag else reference
            right = other[lag:]
        else:
            left = reference[-lag:]
            right = other[: len(other) + lag]
        mask = np.isfinite(left) & np.isfinite(right)
        if int(mask.sum()) < max(8, int(0.5 * len(left))):
            continue
        sample_left = left[mask] - np.mean(left[mask])
        sample_right = right[mask] - np.mean(right[mask])
        scale = float(np.linalg.norm(sample_left) * np.linalg.norm(sample_right))
        if scale:
            scores[index] = float(np.dot(sample_left, sample_right) / scale)
    return lags, scores


def parabolic_delta(previous: float, peak: float, following: float) -> float:
    denominator = previous - 2.0 * peak + following
    if denominator == 0.0:
        return 0.0
    return 0.5 * (previous - following) / denominator


def refine_peak(lags: np.ndarray, scores: np.ndarray) -> dict:
    finite = np.isfinite(scores)
    if not finite.any():
        return {"offset_frames": None, "peak": None, "distinct": False, "saturated": False}
    peak_index = int(np.nanargmax(scores))
    delta = 0.0
    if 0 < peak_index < len(scores) - 1 and np.isfinite(scores[peak_index - 1]) and np.isfinite(scores[peak_index + 1]):
        delta = parabolic_delta(float(scores[peak_index - 1]), float(scores[peak_index]), float(scores[peak_index + 1]))
        if abs(delta) > 0.5:
            delta = 0.0
    outside = scores.copy()
    outside[max(0, peak_index - 1) : peak_index + 2] = np.nan
    second = float(np.nanmax(outside)) if np.isfinite(outside).any() else np.nan
    peak = float(scores[peak_index])
    distinct = bool(peak >= 0.2 and np.isfinite(second) and peak >= second + 0.05)
    return {
        "offset_frames": float(lags[peak_index]) + delta,
        "peak": peak,
        "distinct": distinct,
        "saturated": bool(peak_index in {0, len(scores) - 1}),
    }


def fit_line(times: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    design = np.column_stack([np.ones(len(times)), np.asarray(times, dtype=np.float64)])
    intercept, slope = np.linalg.lstsq(design, np.asarray(values, dtype=np.float64), rcond=None)[0]
    return float(intercept), float(slope)


def judge_residuals(residuals: list[float] | np.ndarray, interval: float) -> dict:
    values = np.asarray(residuals, dtype=np.float64)
    limit = 0.5 * interval
    if values.size == 0 or not np.all(np.isfinite(values)):
        return {"passed": False, "max_abs": None, "limit": limit}
    passed = all(within_half_interval(float(value), interval) for value in values)
    return {"passed": bool(passed), "max_abs": float(np.max(np.abs(values))), "limit": limit}


def measure_pair(
    reference: np.ndarray,
    other: np.ndarray,
    interval: float,
    estimate: tuple[float, float] = ESTIMATE,
    validate: tuple[float, float] = VALIDATE,
    window: float = WINDOW,
    max_lag_seconds: float = MAX_LAG_SECONDS,
) -> dict:
    """Fit offset and drift on estimate only. Judge the held-out residuals as they are."""
    if len(reference) != len(other):
        raise ValueError("motion series must share one time index")
    if not ranges_do_not_leak(estimate, validate, max_lag_seconds):
        raise ValueError("estimate and validation ranges overlap once the lag margin is included")
    max_lag = int(round(max_lag_seconds / interval))
    shorter = interval

    def offsets_for(span: tuple[float, float]) -> list[dict]:
        rows = []
        for start in window_starts(span[0], span[1], window):
            i0 = int(np.round(start / interval))
            i1 = int(np.round((start + window) / interval))
            i1 = min(i1, len(reference))
            if i1 - i0 <= 2 * max_lag + 8:
                continue
            lags, scores = correlate_lag(reference[i0:i1], other[i0:i1], max_lag)
            found = refine_peak(lags, scores)
            found["center"] = start + window / 2.0
            found["offset_seconds"] = None if found["offset_frames"] is None else found["offset_frames"] * interval
            rows.append(found)
        return rows

    estimated = offsets_for(estimate)
    held = offsets_for(validate)
    usable = [row for row in estimated if row["offset_seconds"] is not None and row["distinct"] and not row["saturated"]]
    if len(usable) < 2:
        return {
            "intercept_seconds": None,
            "drift_seconds_per_second": None,
            "estimate_windows": estimated,
            "validation_windows": held,
            "held_out_residuals": [],
            "constant_held_out_residuals": [],
            "held_out": judge_residuals([], shorter),
            "passed": False,
            "reason": "the estimate range has no distinct motion peak",
        }
    times = np.array([row["center"] for row in usable], dtype=np.float64)
    values = np.array([row["offset_seconds"] for row in usable], dtype=np.float64)
    intercept, slope = fit_line(times, values)
    constant = float(np.mean(values))
    residuals = []
    constant_residuals = []
    for row in held:
        if row["offset_seconds"] is None:
            residuals.append(np.nan)
            constant_residuals.append(np.nan)
            continue
        residuals.append(row["offset_seconds"] - (intercept + slope * row["center"]))
        constant_residuals.append(row["offset_seconds"] - constant)
    held_out = judge_residuals(residuals, shorter)
    distinct = all(row["distinct"] and not row["saturated"] for row in held if row["offset_seconds"] is not None)
    passed = bool(held_out["passed"] and distinct and len(held) > 0)
    if not distinct:
        reason = "a held-out window has no distinct motion peak"
    elif not held_out["passed"]:
        reason = "held-out residual exceeds half a frame interval"
    else:
        reason = "held-out residual stays within half a frame interval"
    return {
        "intercept_seconds": intercept,
        "drift_seconds_per_second": slope,
        "constant_offset_seconds": constant,
        "estimate_windows": estimated,
        "validation_windows": held,
        "held_out_residuals": residuals,
        "constant_held_out_residuals": constant_residuals,
        "held_out": held_out,
        "passed": passed,
        "reason": reason,
    }


def place_on_grid(pts: np.ndarray, energy: np.ndarray, interval: float, steps: int) -> np.ndarray:
    """Put each frame's motion on the uniform clock. A frame farther than half an interval is left empty."""
    grid = np.full(steps, np.nan)
    valid = np.flatnonzero(np.isfinite(energy))
    if len(valid) == 0:
        return grid
    event_pts = np.asarray(pts, dtype=np.float64)[valid]
    event_energy = np.asarray(energy, dtype=np.float64)[valid]
    order = np.argsort(event_pts)
    event_pts = event_pts[order]
    event_energy = event_energy[order]
    for step in range(steps):
        moment = step * interval
        index = int(np.searchsorted(event_pts, moment))
        choices = [item for item in (index - 1, index) if 0 <= item < len(event_pts)]
        best = min(choices, key=lambda item: abs(float(event_pts[item]) - moment))
        if within_half_interval(float(event_pts[best]) - moment, interval):
            grid[step] = float(event_energy[best])
    return grid


def moving_mask(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Pixels that changed in the reference view. The other camera does not define this mask."""
    delta = np.abs(current.astype(np.float64) - previous.astype(np.float64))
    cutoff = max(8.0, float(np.percentile(delta, 85)))
    mask = delta >= cutoff
    if int(mask.sum()) < 16:
        mask = delta >= float(np.percentile(delta, 70))
    return mask


def masked_correlation(reference: np.ndarray, other: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 16:
        return float("nan")
    left = reference[mask].astype(np.float64)
    right = other[mask].astype(np.float64)
    left -= left.mean()
    right -= right.mean()
    scale = float(np.linalg.norm(left) * np.linalg.norm(right))
    if scale == 0.0:
        return float("nan")
    return float(np.dot(left, right) / scale)


def appearance_preference(samples: list[dict]) -> dict:
    """Score candidate frame shifts by the picture, not by motion energy.

    Lag 0 is the shift already chosen by the motion model. Another lag is the
    picture's disagreement with that model, in frames.
    """
    totals: dict[int, float] = {}
    counts: dict[int, int] = {}
    for sample in samples:
        mask = moving_mask(sample["previous"], sample["current"])
        for lag, frame in sample["frames"].items():
            value = masked_correlation(sample["current"], frame, mask)
            if np.isfinite(value):
                totals[int(lag)] = totals.get(int(lag), 0.0) + value
                counts[int(lag)] = counts.get(int(lag), 0) + 1
    means = {lag: totals[lag] / counts[lag] for lag in counts}
    if not means:
        return {"best_lag_frames": None, "scores": {}, "estimator_disagreement_frames": None}
    best = max(means, key=means.get)
    return {
        "best_lag_frames": int(best),
        "scores": {str(lag): means[lag] for lag in sorted(means)},
        "estimator_disagreement_frames": int(best),
    }


def appearance_times(span: tuple[float, float], count: int = 5) -> list[float]:
    start, end = span
    if end - start <= 2.0:
        return []
    return [float(value) for value in np.linspace(start + 1.0, end - 1.0, count)]


def frame_energies(frames: np.ndarray) -> np.ndarray:
    """Mean absolute change ending at each frame after the first. frames are gray and shaped (count, height, width)."""
    if len(frames) < 2:
        return np.zeros(0, dtype=np.float64)
    difference = np.abs(frames[1:].astype(np.float64) - frames[:-1].astype(np.float64))
    return difference.mean(axis=(1, 2))


def _decode_ranges(path: Path, width: int, height: int, ranges: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    left, top, side = center_square(width, height)
    expression = "+".join(f"between(n\\,{start}\\,{stop})" for start, stop in ranges)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write(
            f"select={expression},crop={side}:{side}:{left}:{top},scale={ANALYSIS_SIZE}:{ANALYSIS_SIZE},format=gray\n"
        )
        script = Path(handle.name)
    expected = sum(stop - start + 1 for start, stop in ranges)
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
        str(expected),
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
    script.unlink(missing_ok=True)
    if process.wait() != 0:
        detail = b"".join(errors).decode(errors="replace").strip()
        raise RuntimeError(detail or f"ffmpeg failed on {path.name}")
    frame_bytes = ANALYSIS_SIZE * ANALYSIS_SIZE
    if len(raw) != frame_bytes * expected:
        raise RuntimeError(f"decoded {len(raw)} bytes for {expected} frames of {path.name}")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(expected, ANALYSIS_SIZE, ANALYSIS_SIZE)
    cursor = 0
    energy = {}
    for start, stop in ranges:
        count = stop - start + 1
        block = frames[cursor : cursor + count]
        cursor += count
        values = frame_energies(block)
        for offset, value in enumerate(values, start=1):
            energy[start + offset] = float(value)
    return energy


def _read_indexed_frames(path: Path, width: int, height: int, indices: list[int], size: int) -> dict[int, np.ndarray]:
    wanted = sorted({int(index) for index in indices if index >= 0})
    if not wanted:
        return {}
    left, top, side = center_square(width, height)
    expression = "+".join(f"eq(n\\,{index})" for index in wanted)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write(f"select={expression},crop={side}:{side}:{left}:{top},scale={size}:{size},format=gray\n")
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
    script.unlink(missing_ok=True)
    if process.wait() != 0:
        detail = b"".join(errors).decode(errors="replace").strip()
        raise RuntimeError(detail or f"ffmpeg failed on {path.name}")
    frame_bytes = size * size
    if len(raw) != frame_bytes * len(wanted):
        raise RuntimeError(f"decoded {len(raw)} bytes for {len(wanted)} frames of {path.name}")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(len(wanted), size, size)
    return {index: frames[position] for position, index in enumerate(wanted)}


def nearest_index(pts: np.ndarray, moment: float, interval: float) -> int | None:
    index = int(np.argmin(np.abs(pts - moment)))
    if not within_half_interval(float(pts[index]) - moment, interval):
        return None
    return index


def picture_agreement(
    reference: dict,
    other: dict,
    intercept: float,
    slope: float,
    interval: float,
    span: tuple[float, float],
    out: Path,
) -> dict:
    """Compare held-out pictures around the motion model without using motion energy."""
    from PIL import Image

    times = appearance_times(span)
    ref_indices = []
    other_indices = []
    plan = []
    for moment in times:
        current = nearest_index(reference["pts"], moment, interval)
        previous = None if current is None else nearest_index(reference["pts"], moment - interval, interval)
        if current is None or previous is None:
            continue
        predicted = moment + intercept + slope * moment
        frames = {}
        valid = True
        for lag in APPEARANCE_LAGS:
            index = nearest_index(other["pts"], predicted + lag * interval, interval)
            if index is None:
                valid = False
                break
            frames[lag] = index
        if not valid:
            continue
        ref_indices.extend((previous, current))
        other_indices.extend(frames.values())
        plan.append({"time": moment, "previous": previous, "current": current, "frames": frames})
    if not plan:
        return {
            "camera": other["camera"],
            "affects_timing_rule": False,
            "best_lag_frames": None,
            "estimator_disagreement_frames": None,
            "reason": "held-out pictures were not available",
        }
    reference_frames = _read_indexed_frames(reference["path"], reference["width"], reference["height"], ref_indices, APPEARANCE_SIZE)
    other_frames = _read_indexed_frames(other["path"], other["width"], other["height"], other_indices, APPEARANCE_SIZE)
    samples = []
    folder = out / "appearance" / other["camera"]
    reference_folder = out / "appearance" / reference["camera"]
    folder.mkdir(parents=True, exist_ok=True)
    reference_folder.mkdir(parents=True, exist_ok=True)
    for item in plan:
        current = reference_frames[item["current"]]
        samples.append(
            {
                "previous": reference_frames[item["previous"]],
                "current": current,
                "frames": {lag: other_frames[index] for lag, index in item["frames"].items()},
            }
        )
        Image.fromarray(current).save(reference_folder / f"t{item['time']:.1f}.png")
        for lag, index in item["frames"].items():
            Image.fromarray(other_frames[index]).save(folder / f"t{item['time']:.1f}_lag{lag:+d}.png")
    scored = appearance_preference(samples)
    scored["camera"] = other["camera"]
    scored["affects_timing_rule"] = False
    scored["times"] = [item["time"] for item in plan]
    scored["signal"] = "masked correlation of center-square pixels at held-out times"
    if scored["best_lag_frames"] == 0:
        scored["reason"] = "held-out pictures agree with the motion-energy time"
    elif scored["best_lag_frames"] is None:
        scored["reason"] = "held-out pictures had no moving pixels to compare"
    else:
        scored["reason"] = "held-out pictures prefer a different frame from the motion-energy time"
    return scored


def probe_size(path: Path) -> tuple[int, int]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    width, height = (int(part) for part in result.stdout.strip().split(","))
    return width, height


def energy_series(path: Path, pts: np.ndarray, width: int, height: int, spans: list[tuple[float, float]], interval: float) -> np.ndarray:
    ranges = []
    for start, stop in spans:
        first = int(np.searchsorted(pts, start, side="left"))
        last = int(np.searchsorted(pts, stop, side="right")) - 1
        first = max(0, first)
        last = min(len(pts) - 1, last)
        if last > first:
            ranges.append((first, last))
    by_frame = np.full(len(pts), np.nan)
    if ranges:
        for index, value in _decode_ranges(path, width, height, ranges).items():
            by_frame[index] = value
    steps = int(np.floor(float(pts[-1]) / interval)) + 1
    return place_on_grid(pts, by_frame, interval, steps)


def json_number(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def measure_recording(videos: Path, recording: str, out: Path, estimate: tuple[float, float], validate: tuple[float, float]) -> dict:
    if not ranges_do_not_leak(estimate, validate, MAX_LAG_SECONDS):
        raise SystemExit("estimate and validation ranges overlap once the lag margin is included")
    folder = videos / "recordings" / recording
    loaded = []
    for camera in CAMERAS:
        path = folder / camera
        if not path.exists():
            raise SystemExit(f"video is missing: {path}")
        width, height = probe_size(path)
        pts = probe_pts(path)
        if np.any(np.diff(pts) <= 0):
            raise SystemExit(f"PTS is not strictly increasing: {path}")
        loaded.append({"camera": camera, "path": path, "width": width, "height": height, "pts": pts, "interval": frame_interval(pts)})
    interval = min(item["interval"] for item in loaded)
    margin = MAX_LAG_SECONDS
    spans = [(estimate[0] - margin, estimate[1] + margin), (validate[0] - margin, validate[1] + margin)]
    series = []
    for item in loaded:
        print(f"reading motion {item['camera']}", flush=True)
        item["motion"] = energy_series(item["path"], item["pts"], item["width"], item["height"], spans, interval)
        series.append(item)
    length = min(len(item["motion"]) for item in series)
    reference = series[0]
    pairs = []
    for item in series[1:]:
        measured = measure_pair(reference["motion"][:length], item["motion"][:length], interval, estimate, validate)
        measured["camera"] = item["camera"]
        measured["reference"] = reference["camera"]
        measured["frame_count"] = int(len(item["pts"]))
        measured["interval_seconds"] = item["interval"]
        measured["duration_seconds"] = float(item["pts"][-1] - item["pts"][0])
        pairs.append(measured)
    appearance = []
    for item, measured in zip(series[1:], pairs):
        if measured["intercept_seconds"] is None:
            appearance.append(
                {
                    "camera": item["camera"],
                    "affects_timing_rule": False,
                    "best_lag_frames": None,
                    "estimator_disagreement_frames": None,
                    "reason": "no motion model to compare with the pictures",
                }
            )
            continue
        print(f"comparing pictures {item['camera']}", flush=True)
        appearance.append(
            picture_agreement(
                reference,
                item,
                float(measured["intercept_seconds"]),
                float(measured["drift_seconds_per_second"]),
                interval,
                validate,
                out,
            )
        )
    passed = all(item["passed"] for item in pairs)
    payload = {
        "recording": recording,
        "signal": "mean absolute frame difference inside the center square",
        "flow_vectors_compared": False,
        "reference": reference["camera"],
        "reference_frame_count": int(len(reference["pts"])),
        "reference_interval_seconds": reference["interval"],
        "shorter_interval_seconds": interval,
        "half_interval_seconds": 0.5 * interval,
        "estimate_range": list(estimate),
        "validation_range": list(validate),
        "ranges_disjoint_with_lag_margin": True,
        "meets_existing_timing_rule": passed,
        "appearance_check_affects_timing_rule": False,
        "appearance": [
            {
                "camera": item["camera"],
                "best_lag_frames": item.get("best_lag_frames"),
                "estimator_disagreement_frames": item.get("estimator_disagreement_frames"),
                "scores": item.get("scores", {}),
                "times": item.get("times", []),
                "reason": item.get("reason"),
            }
            for item in appearance
        ],
        "pairs": [
            {
                "camera": item["camera"],
                "reference": item["reference"],
                "frame_count": item["frame_count"],
                "duration_seconds": item["duration_seconds"],
                "offset_seconds": json_number(item["intercept_seconds"]),
                "drift_seconds_per_second": json_number(item["drift_seconds_per_second"]),
                "constant_offset_seconds": json_number(item.get("constant_offset_seconds")),
                "held_out_max_abs_seconds": json_number(item["held_out"]["max_abs"]),
                "half_interval_seconds": item["held_out"]["limit"],
                "passed": item["passed"],
                "reason": item["reason"],
                "estimate_offsets": [
                    {"center": row["center"], "offset_seconds": json_number(row["offset_seconds"]), "peak": json_number(row["peak"])}
                    for row in item["estimate_windows"]
                ],
                "validation_residuals": [json_number(value) for value in item["held_out_residuals"]],
                "constant_model_validation_residuals": [json_number(value) for value in item["constant_held_out_residuals"]],
            }
            for item in pairs
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "visual_sync.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure visual sync on one Assembly101 recording.")
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--estimate", type=float, nargs=2, default=ESTIMATE)
    parser.add_argument("--validate", type=float, nargs=2, default=VALIDATE)
    args = parser.parse_args()
    payload = measure_recording(args.videos, args.recording, args.out, (args.estimate[0], args.estimate[1]), (args.validate[0], args.validate[1]))
    print(json.dumps({
        "meets_existing_timing_rule": payload["meets_existing_timing_rule"],
        "half_interval_seconds": payload["half_interval_seconds"],
        "appearance": [
            {
                "camera": item["camera"],
                "estimator_disagreement_frames": item["estimator_disagreement_frames"],
                "reason": item["reason"],
            }
            for item in payload["appearance"]
        ],
        "pairs": [
            {
                "camera": item["camera"],
                "offset_seconds": item["offset_seconds"],
                "drift_seconds_per_second": item["drift_seconds_per_second"],
                "held_out_max_abs_seconds": item["held_out_max_abs_seconds"],
                "passed": item["passed"],
                "reason": item["reason"],
            }
            for item in payload["pairs"]
        ],
    }))


if __name__ == "__main__":
    main()
