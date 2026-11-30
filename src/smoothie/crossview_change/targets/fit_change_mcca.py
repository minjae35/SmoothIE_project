"""Fit per-camera delta PCA and regularized MCCA on target-fit subjects only."""

from __future__ import annotations

import numpy as np

from smoothie.crossview_change.features.bank import SequenceCache, train_cameras, unique_slots
from smoothie.crossview_change.io_utils import read_json, write_json
from smoothie.crossview_change.paths import MANIFEST, TARGET_DIR
from smoothie.crossview_change.spec import LAGS, TRAIN_CAMERAS
from smoothie.crossview_change.targets.linalg import regularized_mcca, scale_directions, weighted_mean, weighted_pca


def _fit_sequences(manifest: dict) -> list[dict]:
    rows = [item for item in manifest["sequences"] if item["role"] == "fit" and item["excluded"] is None]
    leaked = [item["relative"] for item in rows if item["subject_index"] not in (0, 1, 2, 3, 4)]
    if leaked:
        raise ValueError(f"fit rows include held-out subjects: {leaked[:5]}")
    return rows


def build_delta_table(
    sequences: list[dict],
    banks: dict[str, SequenceCache] | None = None,
    cameras: list[int] | None = None,
) -> tuple[list[dict], np.ndarray]:
    samples = []
    for sequence in sequences:
        bank = None if banks is None else banks[sequence["relative"]]
        for anchor, sign in unique_slots(sequence):
            for lag in LAGS:
                frame_b = anchor + sign * lag
                if bank is not None and cameras is not None:
                    if any(not bank.usable(camera, anchor) or not bank.usable(camera, frame_b) for camera in cameras):
                        continue
                samples.append(
                    {
                        "relative": sequence["relative"],
                        "frame_a": anchor,
                        "frame_b": frame_b,
                        "lag": lag,
                        "sign": sign,
                    }
                )
    if not samples:
        raise RuntimeError("every target-fit quartet had a decode failure")
    groups: dict[tuple[str, int], int] = {}
    for sample in samples:
        key = (sample["relative"], sample["lag"])
        groups[key] = groups.get(key, 0) + 1
    sequence_count = len({sample["relative"] for sample in samples})
    weights = np.empty(len(samples), dtype=np.float64)
    for index, sample in enumerate(samples):
        weights[index] = 1.0 / (sequence_count * len(LAGS) * groups[(sample["relative"], sample["lag"])])
    return samples, weights


def stack_deltas(samples: list[dict], banks: dict[str, SequenceCache], cameras: list[int]) -> np.ndarray:
    stacked = np.empty((len(cameras), len(samples), 1536), dtype=np.float64)
    for index, sample in enumerate(samples):
        bank = banks[sample["relative"]]
        for camera_index, camera in enumerate(cameras):
            stacked[camera_index, index] = bank.q(camera, sample["frame_b"]) - bank.q(camera, sample["frame_a"])
    return stacked


def level_means(sequences: list[dict], banks: dict[str, SequenceCache], cameras: list[int]) -> np.ndarray:
    means = np.zeros((len(cameras), 1536), dtype=np.float64)
    sequence_count = len(sequences)
    for camera_index, camera in enumerate(cameras):
        total = np.zeros(1536, dtype=np.float64)
        weight_sum = 0.0
        for sequence in sequences:
            bank = banks[sequence["relative"]]
            unique_frames = sorted(
                frame
                for frame in {int(slot["t"]) + offset for slot in sequence["sampled"] if not slot["duplicate"] for offset in _lags(slot)}
                if bank.usable(camera, frame)
            )
            if not unique_frames:
                continue
            weight = 1.0 / (sequence_count * len(unique_frames))
            for frame in unique_frames:
                total += weight * bank.q(camera, frame)
            weight_sum += weight * len(unique_frames)
        means[camera_index] = total / weight_sum
    return means


def _lags(slot: dict) -> list[int]:
    sign = int(slot["sign"])
    return [0, *[sign * lag for lag in LAGS]]


def fit_change(manifest: dict, banks: dict[str, SequenceCache]) -> dict:
    sequences = _fit_sequences(manifest)
    cameras = list(TRAIN_CAMERAS)
    for sequence in sequences:
        if train_cameras(sequence) != cameras:
            raise ValueError(f"camera set changed for {sequence['relative']}")
    samples, weights = build_delta_table(sequences, banks, cameras)
    deltas = stack_deltas(samples, banks, cameras)
    pca = [weighted_pca(deltas[index], weights, 128) for index in range(len(cameras))]
    mcca = regularized_mcca([item["scores"] for item in pca], weights, n_components=16, ridge_trace_fraction=0.01)
    scaled = scale_directions(
        [item["components"] for item in pca],
        mcca["vectors"],
        [item["scores"] for item in pca],
        weights,
        variance_floor_ratio=1e-6,
    )
    return {
        "cameras": np.asarray(cameras, dtype=np.int32),
        "delta_mean": np.stack([item["mean"] for item in pca], axis=0),
        "pca_components": np.stack([item["components"] for item in pca], axis=0),
        "directions": scaled["directions"],
        "component_variance": scaled["variance"],
        "component_keep": scaled["keep"],
        "eigenvalues": mcca["eigenvalues"],
        "level_mean": level_means(sequences, banks, cameras),
        "weights_sum": float(weights.sum()),
        "n_samples": len(samples),
        "n_sequences": len(sequences),
    }


def save_change_fit(payload: dict) -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in payload.items() if isinstance(value, np.ndarray)}
    meta = {key: value for key, value in payload.items() if not isinstance(value, np.ndarray)}
    np.savez(TARGET_DIR / "fit_stats.npz", **arrays)
    write_json(TARGET_DIR / "fit_stats_meta.json", meta)


def load_change_fit() -> dict:
    with np.load(TARGET_DIR / "fit_stats.npz") as stored:
        payload = {key: stored[key] for key in stored.files}
    return payload


def fit_level(manifest: dict, banks: dict[str, SequenceCache], rank: int, level_mean: np.ndarray) -> dict:
    """Level-feature MCCA. Rank and alpha are inherited; this map is not a gate."""
    sequences = _fit_sequences(manifest)
    cameras = list(TRAIN_CAMERAS)
    rows = []
    weights = []
    sequence_count = len(sequences)
    for sequence in sequences:
        bank = banks[sequence["relative"]]
        frames = sorted(
            frame
            for frame in {int(slot["t"]) + offset for slot in sequence["sampled"] if not slot["duplicate"] for offset in _lags(slot)}
            if all(bank.usable(camera, frame) for camera in cameras)
        )
        if not frames:
            continue
        weight = 1.0 / (sequence_count * len(frames))
        for frame in frames:
            rows.append((sequence["relative"], frame, weight))
            weights.append(weight)
    weights = np.asarray(weights, dtype=np.float64)
    weights /= weights.sum()
    centered = []
    for camera_index, camera in enumerate(cameras):
        block = np.empty((len(rows), 1536), dtype=np.float64)
        for index, (relative, frame, _) in enumerate(rows):
            block[index] = banks[relative].q(camera, frame) - level_mean[camera_index]
        centered.append(block)
    pca = [weighted_pca(block, weights, 128) for block in centered]
    mcca = regularized_mcca([item["scores"] for item in pca], weights, n_components=max(rank, 1), ridge_trace_fraction=0.01)
    scaled = scale_directions(
        [item["components"] for item in pca],
        mcca["vectors"][:, :rank],
        [item["scores"] for item in pca],
        weights,
        variance_floor_ratio=0.0,
    )
    directions = scaled["directions"]
    if directions.shape[-1] < rank:
        raise RuntimeError(f"level MCCA kept {directions.shape[-1]} components, needed {rank}")
    return {
        "directions": directions[:, :, :rank],
        "level_mean": level_mean,
        "eigenvalues": mcca["eigenvalues"][:rank],
        "cameras": np.asarray(cameras, dtype=np.int32),
    }


def main() -> None:
    manifest = read_json(MANIFEST)
    sequences = _fit_sequences(manifest)
    banks = {item["relative"]: SequenceCache(item["relative"]) for item in sequences}
    payload = fit_change(manifest, banks)
    save_change_fit(payload)
    print(
        f"change MCCA samples={payload['n_samples']} kept={int(payload['component_keep'].sum())} "
        f"eig0={float(payload['eigenvalues'][0]):.4f}"
    )


if __name__ == "__main__":
    main()
