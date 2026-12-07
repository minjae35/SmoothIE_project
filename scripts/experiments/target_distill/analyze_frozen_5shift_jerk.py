"""Extract per-shift Frozen CLS and compare log-speed jerk.

The shifts stay at the fixed Frozen+5-shift offsets. Official jerk is the
locked log-speed second difference. A separate chord jerk without unit
normalization is only a diagnosis of scale.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from distill_target_features import load_spins  # noqa: E402
from eval_fourier_proposed import contrast  # noqa: E402
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import SHIFTS, shift_white, to_tensor  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.metrics.trajectory import STEP_FLOOR, log_speed_jerk  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "frozen_5shift"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
GPU_BUDGET = 20 * 60
PROBE_IMAGES = 64


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(value):
        if isinstance(value, dict):
            return {str(key): plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.write_text(json.dumps(plain(payload), indent=2) + "\n")


def frozen_vector(spin_id: str, azimuth: int) -> np.ndarray:
    payload = np.load(CACHE, allow_pickle=True)
    for spin, az, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"]):
        if str(spin) == spin_id and int(az) == azimuth:
            return np.asarray(vector, dtype=np.float64)
    raise RuntimeError("the probe frame is not in the frozen cache")


def encode_raw(model, device, images: list[np.ndarray], shifts: tuple[tuple[int, int], ...]) -> np.ndarray:
    found = np.empty((len(images), len(shifts), 768), dtype=np.float32)
    step = 64
    for start in range(0, len(images), step):
        batch = images[start : start + step]
        shifted = [shift_white(image, dx, dy) for image in batch for dx, dy in shifts]
        tensor = torch.stack([to_tensor(image) for image in shifted])
        with torch.inference_mode():
            encoded = model.encode_cls(normalize_uint8(tensor, device)).float().cpu().numpy()
        found[start : start + len(batch)] = encoded.reshape(len(batch), len(shifts), 768)
    return found


def gather(features: np.ndarray, windows: list[dict], spin_index: dict[str, int]) -> tuple[np.ndarray, list[str]]:
    points = []
    families = []
    for window in windows:
        slots = [int(slot) for slot in window["slots"][:5]]
        if any(slot < 0 or slot > 71 for slot in slots):
            raise RuntimeError("a locked window left the 72-view ring")
        points.append(features[spin_index[window["spin_id"]], slots])
        families.append(window["family"])
    return np.stack(points), families


def chord_jerk(points: np.ndarray, unit: bool) -> tuple[np.ndarray, np.ndarray]:
    rows = np.asarray(points, dtype=np.float64)
    if unit:
        rows = rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-12)
    lengths = np.linalg.norm(np.diff(rows, axis=1), axis=-1)
    valid = np.all(lengths >= STEP_FLOOR, axis=1)
    logged = np.log(np.maximum(lengths, 1e-12))
    jerk = np.mean(np.abs(np.diff(logged, n=2, axis=1)), axis=1)
    jerk = np.where(valid, jerk, np.nan)
    return jerk, lengths


def family_mean(values: np.ndarray, families: list[str]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for family, value in zip(families, values):
        if np.isfinite(value):
            grouped.setdefault(family, []).append(float(value))
    return {family: float(np.mean(rows)) for family, rows in grouped.items()}


def summarize(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    return {"n": int(finite.size), "mean": float(finite.mean()) if finite.size else None}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    if SHIFTS != ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        raise RuntimeError("the fixed 5-shift offsets changed")
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    families = choose_families()["internal_dev"]
    if set(families) & confirmation:
        raise RuntimeError("internal-dev overlaps the confirmation split")
    rows = family_rows(families)
    if [row["family"] for row in rows] != list(families) or len(rows) != 64:
        raise RuntimeError("internal-dev order changed")
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in rows})
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(windows)}")
    images = load_spins(rows)
    flat = [images[index, azimuth] for index in range(len(rows)) for azimuth in range(72)]
    device = torch.device("cuda:0")
    model = BlockStudent().to(device).eval()
    encode_raw(model, device, flat[:4], SHIFTS)
    probe_started = time.perf_counter()
    probe = encode_raw(model, device, flat[:PROBE_IMAGES], SHIFTS)
    probe_seconds = time.perf_counter() - probe_started
    projected = probe_seconds / PROBE_IMAGES * len(flat)
    print(json.dumps({"stage": "speed", "images": PROBE_IMAGES, "seconds": round(probe_seconds, 3), "projected_gpu_seconds": round(projected, 1)}), flush=True)
    if projected > GPU_BUDGET:
        raise RuntimeError(f"projected extraction is {projected:.0f}s, above the 20 GPU-minute budget")
    remainder = encode_raw(model, device, flat[PROBE_IMAGES:], SHIFTS)
    raw = np.concatenate([probe, remainder], axis=0).reshape(len(rows), 72, len(SHIFTS), 768)
    del model
    torch.cuda.empty_cache()
    cached = frozen_vector(rows[0]["spin_id"], 0)
    fresh = l2_normalize_rows(raw[0, 0, 0].reshape(1, -1))[0]
    match = float(np.dot(fresh, l2_normalize_rows(cached.reshape(1, -1))[0]))
    if match < 0.999:
        raise RuntimeError(f"shift 0 does not match the frozen cache: {match}")
    np.savez(
        OUT / "shift_features.npz",
        families=np.asarray(families),
        spins=np.asarray([row["spin_id"] for row in rows]),
        shifts=np.asarray(SHIFTS, dtype=np.int64),
        raw=raw,
    )
    spin_index = {row["spin_id"]: index for index, row in enumerate(rows)}
    view, view_families = gather(raw, windows, spin_index)
    unit = view / np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-12)
    averaged = unit.mean(axis=2)
    official = {}
    official["frozen"], _ = chord_jerk(unit[:, :, 0], True)
    for shift in range(len(SHIFTS)):
        official[f"shift_{shift}"], _ = chord_jerk(unit[:, :, shift], True)
    official["average"], average_lengths = chord_jerk(averaged, True)
    raw_frozen, _ = chord_jerk(view[:, :, 0], False)
    raw_mean, _ = chord_jerk(view.mean(axis=2), False)
    prenorm_mean, prenorm_lengths = chord_jerk(averaged, False)
    library = np.array([log_speed_jerk(unit[index, :, 0]) for index in range(32)], dtype=np.float64)
    if float(np.nanmax(np.abs(library - official["frozen"][:32]))) > 1e-8:
        raise RuntimeError("the vectorized jerk does not match log_speed_jerk")
    valid = np.ones(len(windows), dtype=bool)
    for values in official.values():
        valid &= np.isfinite(values)
    if int(valid.sum()) != len(windows):
        raise RuntimeError(f"only {int(valid.sum())} of 1199 windows have a jerk for every representation")
    kept_families = [family for family, flag in zip(view_families, valid) if flag]
    family_j = {name: family_mean(values[valid], kept_families) for name, values in official.items()}
    shift_names = [f"shift_{shift}" for shift in range(len(SHIFTS))]
    mean_shift_j = np.nanmean(np.stack([official[name][valid] for name in shift_names]), axis=0)
    changes = np.diff(unit, axis=1)
    change_norm = np.linalg.norm(changes, axis=-1)
    mean_change_norm = np.linalg.norm(changes.mean(axis=2), axis=-1)
    cancellation = mean_change_norm / np.maximum(change_norm.mean(axis=-1), 1e-12)
    log_cancel = np.log(np.maximum(cancellation, 1e-12))
    cancel_jerk = np.mean(np.abs(np.diff(log_cancel, n=2, axis=1)), axis=1)
    gap = official["average"][valid] - official["frozen"][valid]
    cancel_gap = cancel_jerk[valid]
    correlation = float(np.corrcoef(gap, cancel_gap)[0, 1])
    proposed = load_proposed()
    proposed_points, _ = gather(
        np.stack([[proposed[(row["spin_id"], azimuth)] for azimuth in range(72)] for row in rows]),
        windows,
        spin_index,
    )
    proposed_j, _ = chord_jerk(proposed_points, True)
    checks = {
        "per_shift_l2_max_abs": float(np.nanmax(np.abs(np.stack([chord_jerk(view[:, :, shift], True)[0] - chord_jerk(unit[:, :, shift], True)[0] for shift in range(5)])))),
        "final_l2_max_abs": float(np.nanmax(np.abs(chord_jerk(averaged, True)[0] - chord_jerk(averaged / np.maximum(np.linalg.norm(averaged, axis=-1, keepdims=True), 1e-12), True)[0]))),
        "library_max_abs": float(np.nanmax(np.abs(library - official["frozen"][:32]))),
    }
    report = {
        "method": "per-shift Frozen CLS on the locked 1199 windows",
        "shifts": [list(item) for item in SHIFTS],
        "temporal_average": False,
        "features": "outputs/smoothie_analysis/frozen_5shift/shift_features.npz",
        "feature_layout": "raw[family, azimuth, shift, 768], unnormalized CLS",
        "speed_probe": {"images": PROBE_IMAGES, "seconds": probe_seconds, "projected_gpu_seconds": projected},
        "cache_match_cosine": match,
        "windows": len(windows),
        "official_j_mean": {name: summarize(values[valid]) for name, values in official.items()},
        "official_j_minus_frozen": {name: contrast(family_j["frozen"], family_j[name]) for name in (*shift_names, "average")},
        "mean_of_shift_j": summarize(mean_shift_j),
        "average_minus_mean_of_shift_j": summarize(official["average"][valid] - mean_shift_j),
        "official_j_invariant_to_l2": checks,
        "magnitude_jerk_mean": {
            "frozen_raw_chords": summarize(raw_frozen[valid]),
            "mean_of_raw_chords": summarize(raw_mean[valid]),
            "mean_of_unit_before_final_l2": summarize(prenorm_mean[valid]),
            "official_average": summarize(official["average"][valid]),
            "prenorm_versus_official_max_abs_log_length": float(np.max(np.abs(np.log(prenorm_lengths[valid]) - np.log(average_lengths[valid])))),
        },
        "cancellation": {
            "surviving_fraction_mean": float(cancellation[valid].mean()),
            "surviving_fraction_within_window_std": float(cancellation[valid].std(axis=1).mean()),
            "log_fraction_jerk_mean": float(cancel_gap.mean()),
            "pearson_with_average_minus_frozen_j": correlation,
            "windows_average_j_higher": float(np.mean(gap > 0)),
        },
        "official_average_minus_proposed": contrast(family_mean(proposed_j[valid], kept_families), family_j["average"]),
        "seconds": time.perf_counter() - started,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "jerk_diagnosis.json", report)
    print(json.dumps({"stage": "done", "projected_gpu_seconds": round(projected, 1), "seconds": round(report["seconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
