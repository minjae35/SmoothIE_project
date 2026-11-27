"""Assembly101 triplet rules from the locked execution note.

These functions do not open videos. The Mac preprocessor supplies PTS,
SMPTE timecode, and pixels. Nothing here equates the start PTS of two cameras.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

REVISION = "bfc15ea5e3f0bc8f8c232af6c1b45aa137a9d967"
CAMERAS = ("C10095_rgb.mp4", "C10119_rgb.mp4", "C10395_rgb.mp4")
PAIRS = tuple((left, right) for left in range(3) for right in range(3) if left != right)
EDGE_SECONDS = 4.0
NEGATIVE_SHIFT = 4.0
FIT_QUOTA = 16_000
DIAGNOSTIC_PER_RECORDING = 32
DIAGNOSTIC_RECORDINGS = 32
STRATA = 12
ROI_SIZE = 64
CHANGE_LEVEL = 12.0 / 255.0
CHANGE_FRACTION = 0.05
CUT_STEP = 0.25
CUT_LEVEL = 0.30
MARGIN = 0.10
CROP = 224
LUMA = np.asarray((0.2989, 0.5870, 0.1140), dtype=np.float64)

UNVERIFIED_WITHOUT_VIDEO = (
    "a shared clock is present in the released files; container SMPTE was absent on the pilot",
    "a burned-in timecode lies inside the center square",
    "real frame spacing, drops, and duplicate RGB frames",
    "16000 fit times and every diagnostic recording are reachable",
    "the fixed human review of 100 fit triplets",
)


@dataclass(frozen=True)
class Stream:
    pts: np.ndarray
    smpte_start: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "pts", np.asarray(self.pts, dtype=np.float64))


def smpte_seconds(text: str, fps: float = 60.0) -> float:
    """Non-drop HH:MM:SS:FF. Drop-frame timecode is rejected, not guessed."""
    if ";" in text:
        raise ValueError("drop-frame timecode is not defined in the protocol")
    hours, minutes, seconds, frames = (int(part) for part in text.split(":"))
    return hours * 3600 + minutes * 60 + seconds + frames / fps


def common_times(stream: Stream) -> np.ndarray:
    """Map this file onto the SMPTE clock without moving its first PTS to zero across cameras."""
    if stream.pts.ndim != 1 or len(stream.pts) < 2:
        raise ValueError("a stream needs at least two PTS values")
    if np.any(np.diff(stream.pts) <= 0):
        raise ValueError("PTS is not strictly increasing")
    return stream.smpte_start + (stream.pts - stream.pts[0])


def file_timestamp(stream: Stream, index: int) -> float:
    """Container PTS for FFmpeg. The SMPTE common clock is not a seek time."""
    if index < 0 or index >= len(stream.pts):
        raise IndexError("frame index is outside the probed PTS")
    return float(stream.pts[int(index)])


def frame_interval(times: np.ndarray) -> float:
    return float(np.median(np.diff(times)))


def nearest_frame(times: np.ndarray, target: float) -> tuple[int, float]:
    index = int(np.argmin(np.abs(times - target)))
    return index, float(times[index] - target)


def overlap_bounds(streams: list[Stream]) -> tuple[float, float]:
    clocks = [common_times(stream) for stream in streams]
    start = max(float(clock[0]) for clock in clocks)
    end = min(float(clock[-1]) for clock in clocks)
    if end <= start:
        raise ValueError("the cameras have no common time overlap")
    return start, end


def anchor_times(start: float, end: float) -> np.ndarray:
    first = int(np.floor(start + EDGE_SECONDS)) + 1
    last = int(np.ceil(end - EDGE_SECONDS)) - 1
    if last < first:
        return np.asarray([], dtype=np.int64)
    return np.arange(first, last + 1, dtype=np.int64)


def within_half_interval(error: float, interval: float) -> bool:
    """Exclude only when the absolute error exceeds half the interval."""
    return abs(error) <= 0.5 * interval


def timing_ok(anchor_error: float, positive_error: float, negative_error: float, positive_gap: float, interval: float) -> bool:
    limit = 0.5 * interval
    return max(abs(anchor_error), abs(positive_error), abs(negative_error), abs(positive_gap)) <= limit


def center_square(width: int, height: int) -> tuple[int, int, int]:
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return left, top, side


def view_window(camera: int, width: int, height: int) -> tuple[int, int, int]:
    """Square used for one fixed camera. left, top, side.

    The two elevated cameras keep the center square. The third camera looks
    along the near edge of the table, and the center square is mostly the rig.
    Its square stays on that near edge for every frame.
    """
    if int(camera) != 2:
        return center_square(width, height)
    side = min(width, height, max(1, int(round(height * 480 / 1080))))
    return (width - side) // 2, height - side, side


def grayscale(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        return array / 255.0 if array.max() > 1 else array
    return array[..., :3] @ LUMA / (255.0 if array.max() > 1 else 1.0)


def roi64(image: np.ndarray) -> np.ndarray:
    """Deterministic 64x64 box average of the center square. No per-frame crop shift."""
    gray = grayscale(image)
    left, top, side = center_square(gray.shape[1], gray.shape[0])
    square = gray[top : top + side, left : left + side]
    edges = np.linspace(0, side, ROI_SIZE + 1, dtype=np.int64)
    out = np.empty((ROI_SIZE, ROI_SIZE), dtype=np.float64)
    for row in range(ROI_SIZE):
        for column in range(ROI_SIZE):
            block = square[edges[row] : edges[row + 1], edges[column] : edges[column + 1]]
            out[row, column] = float(block.mean()) if block.size else 0.0
    return out


def change_fraction(before: np.ndarray, after: np.ndarray) -> float:
    left = np.asarray(before, dtype=np.float64) - np.median(before)
    right = np.asarray(after, dtype=np.float64) - np.median(after)
    return float(np.mean(np.abs(left - right) > CHANGE_LEVEL))


def state_changed(anchor_roi: np.ndarray, anchor_future: np.ndarray, other_roi: np.ndarray, other_future: np.ndarray) -> bool:
    return change_fraction(anchor_roi, anchor_future) >= CHANGE_FRACTION and change_fraction(other_roi, other_future) >= CHANGE_FRACTION


def crosses_cut(samples: list[np.ndarray]) -> bool:
    """Mean absolute difference before median removal. One step above 0.30 rejects the pair."""
    for left, right in zip(samples, samples[1:]):
        if float(np.mean(np.abs(np.asarray(left) - np.asarray(right)))) > CUT_LEVEL:
            return True
    return False


def exact_duplicate(frames: list[np.ndarray]) -> bool:
    raw = [np.ascontiguousarray(frame) for frame in frames]
    return any(np.array_equal(raw[index], raw[other]) for index in range(len(raw)) for other in range(index + 1, len(raw)))


def stratum_of(recording: str, second: int) -> int:
    digest = hashlib.sha256(f"smoothie-assembly-v1|stratum|{recording}|{second}".encode()).hexdigest()
    return int(digest[:8], 16) % STRATA


def pair_and_sign(stratum: int) -> tuple[tuple[int, int], int]:
    if not 0 <= stratum < STRATA:
        raise ValueError("stratum is outside the 12 fixed combinations")
    return PAIRS[stratum // 2], -1 if stratum % 2 == 0 else 1


def recording_order(recordings: list[str], seed: int = 0) -> list[str]:
    def key(name: str) -> str:
        return hashlib.sha256(f"smoothie-assembly-v1|{seed}|{name}".encode()).hexdigest()

    return sorted(recordings, key=key)


def _quota(total: int) -> list[int]:
    base, extra = divmod(total, STRATA)
    return [base + (1 if index < extra else 0) for index in range(STRATA)]


def select_times(eligible: dict[str, dict[int, int]], quota: int, seed: int = 0) -> dict:
    """Round-robin recordings. A time keeps its hashed stratum or is skipped."""
    order = recording_order(list(eligible), seed)
    cursors = {name: 0 for name in order}
    times = {name: sorted(eligible[name]) for name in order}
    targets = _quota(quota)
    counts = [0] * STRATA
    chosen = []
    seen = set()
    while sum(counts) < quota:
        progressed = False
        for name in order:
            if sum(counts) >= quota:
                break
            cursor = cursors[name]
            if cursor >= len(times[name]):
                continue
            second = int(times[name][cursor])
            cursors[name] = cursor + 1
            progressed = True
            key = (name, second)
            if key in seen:
                raise RuntimeError("the same recording time was visited twice")
            seen.add(key)
            stratum = eligible[name][second]
            if stratum != stratum_of(name, second):
                raise RuntimeError("a time arrived with a stratum other than its fixed hash")
            if counts[stratum] >= targets[stratum]:
                continue
            counts[stratum] += 1
            chosen.append({"recording": name, "t": second, "stratum": stratum})
        if not progressed:
            break
    balance = max(counts) - min(counts) if chosen else 0
    return {
        "selected": chosen,
        "counts": counts,
        "complete": len(chosen) == quota and balance <= 1,
        "balance": balance,
    }


def diagnostic_times(eligible: dict[str, dict[int, int]], seed: int = 0) -> dict:
    per_recording = {}
    empty = []
    for name in recording_order(list(eligible), seed):
        result = select_times({name: eligible[name]}, DIAGNOSTIC_PER_RECORDING, seed)
        per_recording[name] = result["selected"]
        if not result["selected"]:
            empty.append(name)
    return {"recordings": per_recording, "empty": empty, "complete": not empty}


def diagnostic_coverage(expected: list[str], eligible: dict[str, dict[int, int]], seed: int = 0) -> dict:
    """A missing diagnostic recording is empty coverage and cannot pass."""
    present = {name: eligible[name] for name in expected if name in eligible}
    report = diagnostic_times(present, seed)
    missing = [name for name in expected if name not in eligible]
    empty = list(report["empty"]) + missing
    return {
        "recordings": report["recordings"],
        "empty": empty,
        "missing": missing,
        "complete": bool(expected) and not empty,
    }


def triplet_loss(anchor, positive, negative):
    """T = mean hinge(0.10 + d(a,p) - d(a,n)) on unit CLS rows. All three branches receive gradient."""
    import torch

    anchor = torch.nn.functional.normalize(anchor.float(), dim=-1)
    positive = torch.nn.functional.normalize(positive.float(), dim=-1)
    negative = torch.nn.functional.normalize(negative.float(), dim=-1)
    distance_positive = 1.0 - (anchor * positive).sum(dim=-1)
    distance_negative = 1.0 - (anchor * negative).sum(dim=-1)
    return torch.relu(MARGIN + distance_positive - distance_negative).mean()


def cache_bytes(fit: int = FIT_QUOTA, diagnostic_recordings: int = DIAGNOSTIC_RECORDINGS, review: int = 100) -> int:
    """Unique 224 RGB frames to copy to the instance. Not the source videos."""
    frames = fit * 3 + diagnostic_recordings * DIAGNOSTIC_PER_RECORDING * 3 + review
    return frames * CROP * CROP * 3


def exposure_versus_abo() -> dict:
    abo_images = 256
    assembly_images = 24
    steps = 2000
    return {
        "abo_only_student_images_per_step": abo_images,
        "assembly_student_images_per_step": abo_images + assembly_images,
        "added_student_images_per_step": assembly_images,
        "added_fraction": assembly_images / abo_images,
        "abo_only_student_exposures": abo_images * steps,
        "assembly_student_exposures": (abo_images + assembly_images) * steps,
        "teacher_exposures_both": 128 * steps,
        "abo_windows_both": 16 * steps,
        "assembly_triplets": 8 * steps,
        "same_abo_schedule_prefix_steps": 250,
        "difference": "Assembly adds 8 triplets per step. A+B is applied only to the candidate.",
    }
