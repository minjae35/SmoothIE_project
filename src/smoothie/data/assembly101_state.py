"""Positive pairs from a held object state.

The half-frame clock is unchanged. A pair is kept only when both cameras are
inside one stable run after the measured correspondence spread is removed from
both ends, and the step from one camera's time to the other's does not cross a
state change. That spread is how far the motion estimate moved on held-out
windows. It is not an upper bound on the true synchronization error.
The 4 second negative, the change gate, and the cut gate stay as they are.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from smoothie.data.assembly101 import (
    CHANGE_FRACTION,
    CUT_STEP,
    DIAGNOSTIC_PER_RECORDING,
    DIAGNOSTIC_RECORDINGS,
    FIT_QUOTA,
    NEGATIVE_SHIFT,
    change_fraction,
    crosses_cut,
    exact_duplicate,
    nearest_frame,
    pair_and_sign,
    recording_order,
    state_changed,
    stratum_of,
)

LONG_ESTIMATE = (30.0, 150.0)
LONG_VALIDATE = (240.0, 360.0)
LONG_DURATION = 360.0


@dataclass(frozen=True)
class Run:
    start: int
    end: int


@dataclass(frozen=True)
class Overlap:
    anchor_run: int
    other_run: int
    start: float
    end: float


def stable_link(before: np.ndarray | None, after: np.ndarray | None) -> bool:
    """The existing change and cut gates both say this step stayed in one state."""
    if before is None or after is None:
        return False
    if crosses_cut([before, after]):
        return False
    return change_fraction(before, after) < CHANGE_FRACTION


def stable_runs(rois: list[np.ndarray | None]) -> list[Run]:
    runs: list[Run] = []
    start = 0
    for index in range(len(rois) - 1):
        if stable_link(rois[index], rois[index + 1]):
            continue
        if index > start:
            runs.append(Run(start, index))
        start = index + 1
    if len(rois) - 1 > start:
        runs.append(Run(start, len(rois) - 1))
    return runs


def run_interior(times: np.ndarray, run: Run, uncertainty: float) -> tuple[float, float] | None:
    """Drop both ends by the correspondence spread. This is not a sync-error bound."""
    start = float(times[run.start]) + uncertainty
    end = float(times[run.end]) - uncertainty
    if end < start:
        return None
    return start, end


def shared_holds(times: np.ndarray, anchor_runs: list[Run], other_runs: list[Run], shift: float, uncertainty: float) -> list[Overlap]:
    """Overlap of two shrunk runs. shift is the other camera's time minus the anchor time."""
    holds = []
    for anchor_index, anchor in enumerate(anchor_runs):
        anchor_span = run_interior(times, anchor, uncertainty)
        if anchor_span is None:
            continue
        for other_index, other in enumerate(other_runs):
            other_span = run_interior(times, other, uncertainty)
            if other_span is None:
                continue
            start = max(anchor_span[0], other_span[0] - shift)
            end = min(anchor_span[1], other_span[1] - shift)
            if end < start:
                continue
            holds.append(Overlap(anchor_index, other_index, start, end))
    return holds


def sample_index(times: np.ndarray, moment: float) -> int | None:
    if len(times) == 0:
        return None
    index = int(np.argmin(np.abs(np.asarray(times, dtype=np.float64) - moment)))
    if abs(float(times[index]) - moment) > CUT_STEP / 2:
        return None
    return index


def crosses_state(rois: list[np.ndarray | None], times: np.ndarray, start: float, end: float) -> bool:
    """True when the step between two times leaves a stable run."""
    first = sample_index(times, min(start, end))
    second = sample_index(times, max(start, end))
    if first is None or second is None:
        return True
    return any(not stable_link(rois[index], rois[index + 1]) for index in range(first, second))


def hold_at(holds: list[Overlap], moment: float) -> Overlap | None:
    for hold in holds:
        if hold.start <= moment <= hold.end:
            return hold
    return None


def cut_between(rois: list[np.ndarray | None], times: np.ndarray, start: float, end: float) -> bool:
    if end < start:
        start, end = end, start
    cursor = start
    samples = []
    while cursor <= end + 1e-9:
        index = sample_index(times, cursor)
        if index is None or rois[index] is None:
            return True
        samples.append(rois[index])
        cursor += CUT_STEP
    return crosses_cut(samples)


def interior_parts(image: np.ndarray) -> list[tuple[float, float, int]]:
    """Colored parts that sit inside the crop, rather than the person or the rig.

    A part touching the border is the person walking in, or a pole leaving the
    frame. A long thin part is a bar of the rig. The remaining parts are the
    assembly pieces.
    """
    rgb = np.asarray(image, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return []
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    peak = rgb[..., :3].max(axis=2)
    base = rgb[..., :3].min(axis=2)
    saturation = np.where(peak > 0, (peak - base) / np.maximum(peak, 1e-6), 0.0)
    colored = (saturation > 0.32) & (peak > 50.0 / 255.0)
    labeled, count = ndimage.label(colored)
    height, width = colored.shape
    parts = []
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labeled == index)
        area = int(len(ys))
        if area < max(8, int(0.0015 * height * width)):
            continue
        if ys.min() <= 1 or xs.min() <= 1 or ys.max() >= height - 2 or xs.max() >= width - 2:
            continue
        box_h = int(ys.max() - ys.min() + 1)
        box_w = int(xs.max() - xs.min() + 1)
        if area / float(box_h * box_w) < 0.25:
            continue
        if max(box_h, box_w) > 3.0 * min(box_h, box_w):
            continue
        parts.append((float(ys.mean()), float(xs.mean()), area))
    return parts


def object_visible(image: np.ndarray, minimum: float = 0.008) -> bool:
    """The crop contains enough of an assembly part to be a training view."""
    height, width = np.asarray(image).shape[:2]
    return sum(area for _y, _x, area in interior_parts(image)) >= minimum * height * width


def _parts_match(left: tuple[float, float, int], right: tuple[float, float, int], scale: float) -> bool:
    distance = ((left[0] - right[0]) ** 2 + (left[1] - right[1]) ** 2) ** 0.5
    small, large = sorted((left[2], right[2]))
    return distance <= 0.08 * scale and small >= 0.67 * large


def object_changed(before: np.ndarray, after: np.ndarray, minimum: float = 0.003) -> bool:
    """True when assembly parts appear, disappear, or move. Hand motion does not count."""
    left = interior_parts(before)
    right = interior_parts(after)
    used = set()
    unmatched = 0
    scale = float(max(np.asarray(before).shape[:2]))
    for part in left:
        match = None
        for index, other in enumerate(right):
            if index in used:
                continue
            if _parts_match(part, other, scale):
                match = index
                break
        if match is None:
            unmatched += part[2]
        else:
            used.add(match)
    unmatched += sum(part[2] for index, part in enumerate(right) if index not in used)
    height, width = np.asarray(before).shape[:2]
    return unmatched >= minimum * height * width


def triplet_image_issue(
    anchor: np.ndarray, anchor_future: np.ndarray, positive: np.ndarray, negative: np.ndarray
) -> str | None:
    """Reject a triplet whose stored views hide the object, or whose negative is only the hands."""
    if not object_visible(anchor) or not object_visible(positive):
        return "hidden"
    if not object_changed(anchor, anchor_future) or not object_changed(positive, negative):
        return "hands"
    return None


def negative_ok(
    anchor_rois: list[np.ndarray | None],
    other_rois: list[np.ndarray | None],
    times: np.ndarray,
    anchor_time: float,
    other_time: float,
    sign: int,
) -> bool:
    """The existing 4 second negative, read on each camera's own clock."""
    anchor_future = anchor_time + sign * NEGATIVE_SHIFT
    other_future = other_time + sign * NEGATIVE_SHIFT
    current_anchor = sample_index(times, anchor_time)
    future_anchor = sample_index(times, anchor_future)
    current_other = sample_index(times, other_time)
    future_other = sample_index(times, other_future)
    if None in {current_anchor, future_anchor, current_other, future_other}:
        return False
    frames = [anchor_rois[current_anchor], anchor_rois[future_anchor], other_rois[current_other], other_rois[future_other]]
    if any(frame is None for frame in frames):
        return False
    if cut_between(other_rois, times, other_time, other_future):
        return False
    return state_changed(frames[0], frames[1], frames[2], frames[3])


def duplicate_triplet(
    anchor_rois: list[np.ndarray | None],
    other_rois: list[np.ndarray | None],
    times: np.ndarray,
    anchor_time: float,
    other_time: float,
    sign: int,
) -> bool:
    """Same rule as the three-frame duplicate check, applied to the center crops used here."""
    indexes = [
        sample_index(times, anchor_time),
        sample_index(times, other_time),
        sample_index(times, other_time + sign * NEGATIVE_SHIFT),
    ]
    if any(index is None for index in indexes):
        return True
    frames = [anchor_rois[indexes[0]], other_rois[indexes[1]], other_rois[indexes[2]]]
    if any(frame is None for frame in frames):
        return True
    return exact_duplicate(frames)


def camera_shift(anchor_intercept: float, anchor_slope: float, other_intercept: float, other_slope: float, moment: float) -> tuple[float, float]:
    """Map a reference-clock second to the two camera clocks and return both times."""
    anchor_time = moment + anchor_intercept + anchor_slope * moment
    other_time = moment + other_intercept + other_slope * moment
    return anchor_time, other_time


def _window_usable(row: dict, residual: float) -> bool:
    return bool(
        row.get("distinct")
        and not row.get("saturated")
        and row.get("offset_seconds") is not None
        and np.isfinite(residual)
    )


def clock_from_measurement(measured: dict, window: float = 8.0) -> dict | None:
    """Use the held-out residual where the motion peak is distinct.

    A window without a distinct peak is left unused. It does not invent a
    tolerance, and it does not erase the windows that do have one. Fewer than
    two distinct held-out windows leaves the correspondence undefined.
    """
    if measured.get("intercept_seconds") is None or measured.get("drift_seconds_per_second") is None:
        return None
    held = list(measured.get("validation_windows") or [])
    residuals = list(measured.get("held_out_residuals") or [])
    if not held or len(residuals) != len(held):
        return None
    good = []
    excluded = []
    for row, residual in zip(held, residuals):
        value = float(residual)
        if _window_usable(row, value):
            good.append(abs(value))
            continue
        if row.get("center") is not None:
            center = float(row["center"])
            excluded.append([center - window / 2.0, center + window / 2.0])
    if len(good) < 2:
        return None
    return {
        "intercept": float(measured["intercept_seconds"]),
        "slope": float(measured["drift_seconds_per_second"]),
        "uncertainty": float(max(good)),
        "excluded": excluded,
    }


def ambiguity_seconds(lags: np.ndarray, scores: np.ndarray, interval: float, margin: float = 0.05) -> float | None:
    """How far a nearly equal correlation peak sits from the best lag.

    Peaks within this distance can still be the same sampled state. A rival
    past one sample means this window does not pick one state.
    """
    finite = np.isfinite(scores)
    if not finite.any():
        return None
    peak_index = int(np.nanargmax(scores))
    if float(scores[peak_index]) < 0.2:
        return None
    close = finite & (scores >= float(scores[peak_index]) - margin)
    spread = float(np.max(np.abs(np.asarray(lags, dtype=np.float64)[close] - float(lags[peak_index]))))
    return spread * interval


def _confirms_state(row: dict) -> bool:
    ambiguity = row.get("ambiguity_seconds")
    peak = row.get("peak")
    return bool(
        peak is not None
        and float(peak) >= 0.2
        and not row.get("saturated")
        and row.get("offset_seconds") is not None
        and ambiguity is not None
        and float(ambiguity) <= CUT_STEP
    )


def clock_from_state_windows(estimate_rows: list[dict], held_rows: list[dict], window: float = 8.0) -> dict | None:
    """Fit the correspondence on windows that point at one state, and keep their held-out miss."""
    usable = [row for row in estimate_rows if _confirms_state(row)]
    if len(usable) < 2:
        return None
    times = np.array([row["center"] for row in usable], dtype=np.float64)
    values = np.array([row["offset_seconds"] for row in usable], dtype=np.float64)
    design = np.column_stack([np.ones(len(times)), times])
    intercept, slope = np.linalg.lstsq(design, values, rcond=None)[0]
    confirming = []
    excluded = []
    for row in held_rows:
        span = [float(row["center"]) - window / 2.0, float(row["center"]) + window / 2.0]
        if not _confirms_state(row):
            excluded.append(span)
            continue
        residual = abs(float(row["offset_seconds"]) - (float(intercept) + float(slope) * float(row["center"])))
        confirming.append(max(residual, float(row["ambiguity_seconds"])))
    if len(confirming) < 2:
        return None
    return {
        "intercept": float(intercept),
        "slope": float(slope),
        "uncertainty": float(max(confirming)),
        "excluded": excluded,
    }


def uncertainty_from_measurement(measured: dict) -> float | None:
    """Held-out residual of a distinct correspondence. A failed peak leaves this undefined."""
    clock = clock_from_measurement(measured)
    if clock is None:
        return None
    return float(clock["uncertainty"])


def _covered(clock: dict, moment: float) -> bool:
    for start, end in clock.get("excluded") or []:
        if start <= moment <= end:
            return False
    return True


def triplet_candidates(
    recording: str,
    times: np.ndarray,
    rois: list[list[np.ndarray | None]],
    clocks: list[dict | None],
) -> dict:
    """Integer reference-clock seconds whose predetermined pair shares one hold and has a 4 second negative.

    clocks[i] is None when that camera has no measured correspondence.
    The reference camera uses intercept 0 and slope 0.
    """
    if len(times) < 2:
        return {
            "selected": [],
            "rejected_cross_state": 0,
            "rejected_negative": 0,
            "rejected_duplicate": 0,
            "skipped_no_correspondence": 0,
            "run_count": [0, 0, 0],
            "run_duration_seconds": [[], [], []],
        }
    runs = [stable_runs(camera) for camera in rois]
    selected = []
    rejected_cross_state = 0
    rejected_negative = 0
    rejected_duplicate = 0
    skipped_no_correspondence = 0
    first = int(np.ceil(float(times[0]) + NEGATIVE_SHIFT))
    last = int(np.floor(float(times[-1]) - NEGATIVE_SHIFT))
    for second in range(first, last + 1):
        stratum = stratum_of(recording, second)
        pair, sign = pair_and_sign(stratum)
        anchor, other = pair
        anchor_clock = clocks[anchor]
        other_clock = clocks[other]
        if anchor_clock is None or other_clock is None:
            skipped_no_correspondence += 1
            continue
        if not _covered(anchor_clock, float(second)) or not _covered(other_clock, float(second)):
            skipped_no_correspondence += 1
            continue
        uncertainty = max(float(anchor_clock["uncertainty"]), float(other_clock["uncertainty"]))
        anchor_time, other_time = camera_shift(
            float(anchor_clock["intercept"]),
            float(anchor_clock["slope"]),
            float(other_clock["intercept"]),
            float(other_clock["slope"]),
            float(second),
        )
        shift = other_time - anchor_time
        if crosses_state(rois[anchor], times, float(second), anchor_time) or crosses_state(rois[other], times, float(second), other_time):
            rejected_cross_state += 1
            continue
        holds = shared_holds(times, runs[anchor], runs[other], shift, uncertainty)
        if hold_at(holds, anchor_time) is None:
            anchor_run = _run_at(runs[anchor], times, anchor_time)
            other_run = _run_at(runs[other], times, other_time)
            if anchor_run is not None and other_run is not None and not _spans_overlap(times, anchor_run, other_run, shift):
                rejected_cross_state += 1
            continue
        if duplicate_triplet(rois[anchor], rois[other], times, anchor_time, other_time, sign):
            rejected_duplicate += 1
            continue
        if not negative_ok(rois[anchor], rois[other], times, anchor_time, other_time, sign):
            rejected_negative += 1
            continue
        selected.append(
            {
                "t": second,
                "stratum": stratum,
                "anchor": anchor,
                "other": other,
                "sign": sign,
                "anchor_time": anchor_time,
                "other_time": other_time,
            }
        )
    durations = [[float(times[run.end] - times[run.start]) for run in camera] for camera in runs]
    return {
        "selected": selected,
        "rejected_cross_state": rejected_cross_state,
        "rejected_negative": rejected_negative,
        "rejected_duplicate": rejected_duplicate,
        "skipped_no_correspondence": skipped_no_correspondence,
        "run_count": [len(camera) for camera in runs],
        "run_duration_seconds": durations,
    }


def _run_at(runs: list[Run], times: np.ndarray, moment: float) -> Run | None:
    for run in runs:
        if float(times[run.start]) <= moment <= float(times[run.end]):
            return run
    return None


def _spans_overlap(times: np.ndarray, anchor: Run, other: Run, shift: float) -> bool:
    start = max(float(times[anchor.start]), float(times[other.start]) - shift)
    end = min(float(times[anchor.end]), float(times[other.end]) - shift)
    return end >= start


def triplet_frame_indices(item: dict, pts: list[np.ndarray]) -> dict:
    """Frame numbers for the anchor, the positive, and the 4 second negative."""
    anchor_frame, _anchor_error = nearest_frame(pts[item["anchor"]], float(item["anchor_time"]))
    positive_frame, _positive_error = nearest_frame(pts[item["other"]], float(item["other_time"]))
    negative_frame, _negative_error = nearest_frame(
        pts[item["other"]], float(item["other_time"]) + int(item["sign"]) * NEGATIVE_SHIFT
    )
    anchor_future, _future_error = nearest_frame(
        pts[item["anchor"]], float(item["anchor_time"]) + int(item["sign"]) * NEGATIVE_SHIFT
    )
    return {
        "anchor_frame": int(anchor_frame),
        "positive_frame": int(positive_frame),
        "negative_frame": int(negative_frame),
        "anchor_future_frame": int(anchor_future),
    }


def extra_fit_recordings(ordered_fit: list[str], pilot: str, count: int = 3) -> list[str]:
    """The next fit recordings in the locked sampling order, after the pilot already scanned."""
    return [name for name in ordered_fit if name != pilot][:count]


def eta_seconds(done: int, total: int, elapsed: float) -> float | None:
    if done <= 0 or total < done:
        return None
    return elapsed * (total - done) / done


def progress_bar(done: int, total: int, elapsed: float, width: int = 24) -> str:
    fraction = 0.0 if total <= 0 else done / total
    filled = min(width, int(round(width * fraction)))
    eta = eta_seconds(done, total, elapsed)
    if eta is None:
        eta_text = "ETA unknown"
    else:
        minutes, seconds = divmod(int(round(eta)), 60)
        hours, minutes = divmod(minutes, 60)
        eta_text = f"ETA {hours:d}:{minutes:02d}:{seconds:02d}"
    return f"[{'#' * filled}{'-' * (width - filled)}] {done}/{total} {eta_text}"


def _range_gap_holds(estimate: tuple[float, float], validate: tuple[float, float], margin: float) -> bool:
    spans = sorted(
        (
            (estimate[0] - margin, estimate[1] + margin),
            (validate[0] - margin, validate[1] + margin),
        )
    )
    return spans[0][1] <= spans[1][0]


def _window_count(start: float, end: float, window: float) -> int:
    if window <= 0 or end + 1e-9 < start + window:
        return 0
    return int(np.floor((end - start) / window + 1e-9))


def correspondence_ranges(
    duration: float, window: float = 8.0, margin: float = 2.0
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Keep the long-video spans, and scale the same fractions when the video is shorter.

    The estimate span and the held-out span stay apart by the lag margin. Each
    one still has to contain two windows. A shorter video that cannot do that
    has no correspondence, and the peak and ambiguity rules are not loosened.
    """
    if not np.isfinite(duration) or duration <= 0:
        return None
    if duration >= LONG_DURATION:
        estimate, validate = LONG_ESTIMATE, LONG_VALIDATE
    else:
        scale = duration / LONG_DURATION
        estimate = (LONG_ESTIMATE[0] * scale, LONG_ESTIMATE[1] * scale)
        validate = (LONG_VALIDATE[0] * scale, LONG_VALIDATE[1] * scale)
    if not _range_gap_holds(estimate, validate, margin):
        return None
    if _window_count(*estimate, window) < 2 or _window_count(*validate, window) < 2:
        return None
    return estimate, validate


def published_cache_issue(cache: Path, report: dict) -> str | None:
    """The three published files agree, or this says which check failed."""
    cache = Path(cache)
    index_path = cache / "frame_index.json"
    frames_path = cache / "frames.npy"
    report_path = cache / "quality_report.json"
    if not index_path.is_file() or not frames_path.is_file() or not report_path.is_file():
        return "frames.npy, frame_index.json, and quality_report.json must all be present"
    try:
        index = json.loads(index_path.read_text())
    except json.JSONDecodeError:
        return "frame_index.json is not readable"
    if not isinstance(index, list):
        return "frame_index.json is not a list"
    frames = np.load(frames_path, mmap_mode="r")
    fit_rows = [row for row in index if row.get("split") == "fit"]
    diagnostic_rows = [row for row in index if row.get("split") == "diagnostic"]
    if any(row.get("split") not in {"fit", "diagnostic"} for row in index):
        return "frame_index.json has a row that is not fit or diagnostic"
    if len(fit_rows) != FIT_QUOTA or report.get("fit_selected") != FIT_QUOTA or report.get("frames_written") != frames.shape[0]:
        return "the fit frames do not match the 16000 quota"
    by_recording: dict[str, int] = {}
    for row in diagnostic_rows:
        by_recording[row.get("recording")] = by_recording.get(row.get("recording"), 0) + 1
    if len(by_recording) != DIAGNOSTIC_RECORDINGS or any(count < 1 or count > DIAGNOSTIC_PER_RECORDING for count in by_recording.values()):
        return "the diagnostic frames do not cover every diagnostic recording"
    if report.get("diagnostic_selected") != len(diagnostic_rows):
        return "the quality report does not match the diagnostic frame index"
    slots = []
    for row in index:
        try:
            second = int(row["t"])
            stratum = int(row["stratum"])
        except (KeyError, TypeError, ValueError):
            return "a frame-index row is missing its time or stratum"
        if stratum != stratum_of(row.get("recording"), second) or len(row.get("frames") or []) != 3:
            return "a frame-index row does not match its stratum"
        slots.extend(int(slot) for slot in row["frames"])
    if slots != list(range(len(slots))):
        return "frame slots are missing or repeated"
    if frames.shape != (len(slots), 224, 224, 3) or frames.dtype != np.uint8:
        return "frames.npy does not contain the indexed 224 images"
    return None


def page_rows(rows: list, page_size: int) -> list[list]:
    if page_size <= 0:
        raise ValueError("a contact sheet page needs at least one row")
    return [rows[index : index + page_size] for index in range(0, len(rows), page_size)]
