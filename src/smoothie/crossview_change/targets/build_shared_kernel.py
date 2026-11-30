"""Freeze h(s) and alpha from the selected change components."""

from __future__ import annotations

import numpy as np

from smoothie.crossview_change.features.bank import SequenceCache
from smoothie.crossview_change.io_utils import read_json, write_json
from smoothie.crossview_change.paths import MANIFEST, TARGET_DIR
from smoothie.crossview_change.spec import LAGS, TRAIN_CAMERAS
from smoothie.crossview_change.targets.fit_change_mcca import fit_level, load_change_fit
from smoothie.crossview_change.targets.linalg import alpha_from_calibration, kernel_features, state_codes


def _frames(sequence: dict) -> list[int]:
    frames = set()
    for slot in sequence["sampled"]:
        if slot["duplicate"]:
            continue
        anchor, sign = int(slot["t"]), int(slot["sign"])
        frames.add(anchor)
        for lag in LAGS:
            frames.add(anchor + sign * lag)
    return sorted(frames)


def _level_matrix(sequence: dict, bank: SequenceCache, directions: np.ndarray, level_mean: np.ndarray) -> tuple[list[int], np.ndarray]:
    cameras = [camera for camera in TRAIN_CAMERAS if camera in bank.camera_index]
    frames = [frame for frame in _frames(sequence) if all(bank.usable(camera, frame) for camera in cameras)]
    level = np.empty((len(cameras), len(frames), directions.shape[-1]), dtype=np.float64)
    for camera_index, camera in enumerate(cameras):
        direction_index = list(TRAIN_CAMERAS).index(camera)
        for frame_index, frame in enumerate(frames):
            level[camera_index, frame_index] = (bank.q(camera, frame).astype(np.float64) - level_mean[direction_index]) @ directions[direction_index]
    return frames, level


def standardize_and_map(
    sequences: list[dict],
    banks: dict[str, SequenceCache],
    directions: np.ndarray,
    level_mean: np.ndarray,
    drop_tiny: bool = True,
) -> dict:
    fit_sequences = [item for item in sequences if item["role"] == "fit" and item["excluded"] is None]
    blocks, weights = [], []
    sequence_count = len(fit_sequences)
    for sequence in fit_sequences:
        frames, level = _level_matrix(sequence, banks[sequence["relative"]], directions, level_mean)
        blocks.append(level)
        weights.append(np.full(len(frames), 1.0 / (sequence_count * max(len(frames), 1))))
    fit_level = np.concatenate([block.transpose(1, 0, 2) for block in blocks], axis=0)
    # state_codes expects [V, N, K]
    fit_view_major = np.concatenate(blocks, axis=1)
    stats = state_codes(fit_view_major, np.concatenate(weights), std_floor=1e-6 if drop_tiny else 0.0)
    keep = stats["keep"] if drop_tiny else np.ones(stats["std"].shape[0], dtype=bool)
    stats["std"] = np.maximum(stats["std"], 1e-6)
    if not np.any(keep):
        raise RuntimeError("every selected component has near-zero state variance")
    mapped = {}
    for sequence in sequences:
        if sequence["excluded"] is not None or sequence["role"] not in {"fit", "calibration", "val"}:
            continue
        frames, level = _level_matrix(sequence, banks[sequence["relative"]], directions, level_mean)
        codes = level.mean(axis=0)
        standardized = (codes[:, keep] - stats["mean"][keep]) / stats["std"][keep]
        mapped[sequence["relative"]] = {"frames": np.asarray(frames, dtype=np.int32), "h": kernel_features(standardized).astype(np.float32)}
    return {"map": mapped, "keep": keep, "mean": stats["mean"], "std": stats["std"]}


def main() -> None:
    manifest = read_json(MANIFEST)
    calibration = read_json(TARGET_DIR / "calibration.json")
    if calibration["status"] != "signal_pass":
        raise SystemExit(calibration["status"])
    fit = load_change_fit()
    selected = np.asarray(calibration["selected_indices"], dtype=np.int64)
    directions = fit["directions"][:, :, selected]
    level_mean = fit["level_mean"]
    sequences = manifest["sequences"]
    banks = {
        item["relative"]: SequenceCache(item["relative"])
        for item in sequences
        if item["excluded"] is None and item["role"] in {"fit", "calibration", "val"}
    }
    frozen = standardize_and_map(sequences, banks, directions, level_mean)
    min_r2 = np.asarray(calibration["min_level_r2"], dtype=np.float64)[selected][frozen["keep"]]
    alpha = alpha_from_calibration(min_r2, cap=0.5)
    rank = int(frozen["keep"].sum())
    level = fit_level(manifest, {key: banks[key] for key in banks if any(item["relative"] == key and item["role"] == "fit" for item in sequences)}, rank, level_mean)
    level_frozen = standardize_and_map(sequences, banks, level["directions"], level["level_mean"], drop_tiny=False)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    change_frames, change_h, change_keys = [], [], []
    level_h = []
    for relative, payload in frozen["map"].items():
        change_keys.append(relative)
        change_frames.append(payload["frames"])
        change_h.append(payload["h"])
        level_payload = level_frozen["map"][relative]
        if not np.array_equal(payload["frames"], level_payload["frames"]):
            raise RuntimeError(f"change and level kernels do not share frames for {relative}")
        level_h.append(level_payload["h"])
    np.savez(
        TARGET_DIR / "shared_kernel.npz",
        keys=np.asarray(change_keys),
        **{f"frames_{index}": frames for index, frames in enumerate(change_frames)},
        **{f"h_{index}": value for index, value in enumerate(change_h)},
        **{f"h_level_{index}": value for index, value in enumerate(level_h)},
    )
    write_json(
        TARGET_DIR / "kernel_meta.json",
        {
            "alpha": alpha,
            "rank": rank,
            "selected_indices": selected.tolist(),
            "surviving_local_indices": np.flatnonzero(frozen["keep"]).tolist(),
            "keys": change_keys,
        },
    )
    print(f"alpha={alpha:.4f} rank={rank}")


if __name__ == "__main__":
    main()
