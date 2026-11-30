"""Shared single-image calibration. Failure stops student training."""

from __future__ import annotations

import numpy as np

from smoothie.crossview_change.features.bank import SequenceCache
from smoothie.crossview_change.io_utils import jsonable, read_json, write_json
from smoothie.crossview_change.paths import MANIFEST, TARGET_DIR
from smoothie.crossview_change.spec import LAGS
from smoothie.crossview_change.targets.fit_change_mcca import load_change_fit
from smoothie.crossview_change.targets.linalg import fit_shared_ridge, holm_mask, weighted_correlation, weighted_r2


def _unique_slots(sequence: dict) -> list[tuple[int, int]]:
    slots = []
    for slot in sequence["sampled"]:
        key = (int(slot["t"]), int(slot["sign"]))
        if key not in slots:
            slots.append(key)
    return slots


def _project_delta(bank, camera, frame_a, frame_b, mean, direction):
    delta = bank.q(camera, frame_b).astype(np.float64) - bank.q(camera, frame_a).astype(np.float64) - mean
    return delta @ direction


def _project_level(bank, camera, frame, mean, direction):
    return (bank.q(camera, frame).astype(np.float64) - mean) @ direction


def _pair_ok(bank: SequenceCache, cameras: list[int], frame_a: int, frame_b: int) -> bool:
    return all(bank.usable(camera, frame_a) and bank.usable(camera, frame_b) for camera in cameras)


def collect_sequence(sequence: dict, bank: SequenceCache, fit: dict) -> dict | None:
    cameras = [int(camera) for camera in fit["cameras"]]
    direction = fit["directions"]
    rank = direction.shape[-1]
    unique = [
        (anchor, sign)
        for anchor, sign in _unique_slots(sequence)
        if all(_pair_ok(bank, cameras, anchor, anchor + sign * lag) for lag in LAGS)
    ]
    if not unique:
        return None
    anchors, lags, views = len(unique), len(LAGS), len(cameras)
    delta = np.empty((anchors, lags, views, rank), dtype=np.float64)
    z0_a = np.empty((anchors, lags, views, 1536), dtype=np.float64)
    z0_b = np.empty((anchors, lags, views, 1536), dtype=np.float64)
    for anchor_index, (anchor, sign) in enumerate(unique):
        for lag_index, lag in enumerate(LAGS):
            frame_b = anchor + sign * lag
            for camera_index, camera in enumerate(cameras):
                delta[anchor_index, lag_index, camera_index] = _project_delta(
                    bank, camera, anchor, frame_b, fit["delta_mean"][camera_index], direction[camera_index]
                )
                z0_a[anchor_index, lag_index, camera_index] = bank.z0(camera, anchor)
                z0_b[anchor_index, lag_index, camera_index] = bank.z0(camera, frame_b)
    frames = sorted({anchor + sign * lag for anchor, sign in unique for lag in (0, *LAGS)})
    level = np.empty((len(frames), views, rank), dtype=np.float64)
    center = np.empty((len(frames), views, 1536), dtype=np.float64)
    for frame_index, frame in enumerate(frames):
        for camera_index, camera in enumerate(cameras):
            level[frame_index, camera_index] = _project_level(
                bank, camera, frame, fit["level_mean"][camera_index], direction[camera_index]
            )
            center[frame_index, camera_index] = bank.z0(camera, frame)
    ordered = [
        (int(slot["t"]), int(slot["sign"]))
        for slot in sequence["sampled"]
        if all(_pair_ok(bank, cameras, int(slot["t"]), int(slot["t"]) + int(slot["sign"]) * lag) for lag in LAGS)
    ]
    if not ordered:
        return None
    slots = np.empty((len(ordered), lags, views, rank), dtype=np.float64)
    for slot_index, (anchor, sign) in enumerate(ordered):
        for lag_index, lag in enumerate(LAGS):
            for camera_index, camera in enumerate(cameras):
                slots[slot_index, lag_index, camera_index] = _project_delta(
                    bank, camera, anchor, anchor + sign * lag, fit["delta_mean"][camera_index], direction[camera_index]
                )
    return {
        "relative": sequence["relative"],
        "subject_index": int(sequence["subject_index"]),
        "role": sequence["role"],
        "delta": delta,
        "z0_a": z0_a,
        "z0_b": z0_b,
        "level": level,
        "center": center,
        "slots": slots,
    }


def _loo(values: np.ndarray) -> np.ndarray:
    return (values.sum(axis=-2, keepdims=True) - values) / (values.shape[-2] - 1)


def flatten_delta(packs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    blocks, weights = [], []
    sequence_count = max(len(packs), 1)
    for pack in packs:
        anchors, lags, views, rank = pack["delta"].shape
        blocks.append(pack["delta"].reshape(anchors * lags, views, rank))
        weights.append(np.full(anchors * lags, 1.0 / (sequence_count * lags * max(anchors, 1))))
    return np.concatenate(blocks), np.concatenate(weights)


def min_change_correlation(delta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    loo = _loo(delta)
    scores = np.empty(delta.shape[-1], dtype=np.float64)
    for component in range(delta.shape[-1]):
        scores[component] = min(
            weighted_correlation(delta[:, camera, component], loo[:, camera, component], weights)
            for camera in range(delta.shape[1])
        )
    return scores


def level_design(packs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features, targets, weights, camera_ids = [], [], [], []
    sequence_count = max(len(packs), 1)
    for pack in packs:
        frames, views, _ = pack["level"].shape
        loo = _loo(pack["level"])
        weight = 1.0 / (sequence_count * views * max(frames, 1))
        for camera in range(views):
            features.append(pack["center"][:, camera])
            targets.append(loo[:, camera])
            weights.append(np.full(frames, weight))
            camera_ids.append(np.full(frames, camera, dtype=np.int32))
    return np.concatenate(features), np.concatenate(targets), np.concatenate(weights), np.concatenate(camera_ids)


def per_camera_r2(target: np.ndarray, prediction: np.ndarray, weights: np.ndarray, camera_ids: np.ndarray, views: int) -> np.ndarray:
    rank = target.shape[1]
    scores = np.empty((views, rank), dtype=np.float64)
    for camera in range(views):
        chosen = camera_ids == camera
        for component in range(rank):
            scores[camera, component] = weighted_r2(target[chosen, component], prediction[chosen, component], weights[chosen])
    return scores


def delta_design(packs: list[dict], coefficient: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    predictions, targets, weights, camera_ids = [], [], [], []
    sequence_count = max(len(packs), 1)
    for pack in packs:
        anchors, lags, views, rank = pack["delta"].shape
        predicted = (pack["z0_b"] - pack["z0_a"]) @ coefficient
        loo = _loo(pack["delta"])
        count = anchors * lags * views
        weight = np.full(count, 1.0 / (sequence_count * lags * max(anchors, 1)))
        predictions.append(predicted.reshape(count, rank))
        targets.append(loo.reshape(count, rank))
        weights.append(weight)
        camera_ids.append(np.tile(np.arange(views, dtype=np.int32), anchors * lags))
    return (
        np.concatenate(predictions),
        np.concatenate(targets),
        np.concatenate(weights),
        np.concatenate(camera_ids),
    )


def _slot_correlation(slots: np.ndarray) -> np.ndarray:
    count, _, views, rank = slots.shape
    flat = slots.reshape(count * slots.shape[1], views, rank)
    weights = np.ones(flat.shape[0], dtype=np.float64)
    return min_change_correlation(flat, weights)


def surrogate_p_values(packs: list[dict], observed: np.ndarray, repeats: int, seed: int) -> dict:
    slots = np.stack([pack["slots"] for pack in packs], axis=0)
    sequences, anchors, lags, views, rank = slots.shape
    generator = np.random.default_rng(seed)
    exceed_permute = np.zeros(rank, dtype=np.int32)
    exceed_shift = np.zeros(rank, dtype=np.int32)
    for _ in range(repeats):
        permuted = np.empty_like(slots)
        for camera in range(views):
            order = generator.permutation(sequences)
            permuted[:, :, :, camera, :] = slots[order, :, :, camera, :]
        flat = permuted.reshape(sequences * anchors * lags, views, rank)
        exceed_permute += _slot_correlation(flat.reshape(sequences * anchors, lags, views, rank)) >= observed
        shifted = np.empty_like(slots)
        for sequence in range(sequences):
            for camera in range(views):
                shift = int(generator.integers(4, 13))
                shifted[sequence, :, :, camera, :] = np.roll(slots[sequence, :, :, camera, :], shift, axis=0)
        exceed_shift += _slot_correlation(shifted.reshape(sequences * anchors, lags, views, rank)) >= observed
    denominator = repeats + 1
    p_permute = (1 + exceed_permute) / denominator
    p_shift = (1 + exceed_shift) / denominator
    return {"permute": p_permute, "shift": p_shift, "combined": np.maximum(p_permute, p_shift)}


def bootstrap_lower(packs: list[dict], ridge: dict, repeats: int, seed: int) -> dict:
    generator = np.random.default_rng(seed)
    count = len(packs)
    coefficient = ridge["coefficient"]
    intercept = ridge["intercept"]
    corr_draws = []
    level_draws = []
    delta_draws = []
    for _ in range(repeats):
        chosen = [packs[int(index)] for index in generator.integers(0, count, size=count)]
        delta, weights = flatten_delta(chosen)
        corr_draws.append(min_change_correlation(delta, weights))
        features, target, level_weights, camera_ids = level_design(chosen)
        level_prediction = features @ coefficient + intercept
        level_draws.append(np.min(per_camera_r2(target, level_prediction, level_weights, camera_ids, delta.shape[1]), axis=0))
        pred_d, tgt_d, w_d, cam_d = delta_design(chosen, coefficient)
        delta_draws.append(np.min(per_camera_r2(tgt_d, pred_d, w_d, cam_d, delta.shape[1]), axis=0))
    return {
        "correlation": np.percentile(np.stack(corr_draws), 5, axis=0),
        "level_r2": np.percentile(np.stack(level_draws), 5, axis=0),
        "delta_r2": np.percentile(np.stack(delta_draws), 5, axis=0),
    }


def evaluate(manifest: dict, banks: dict[str, SequenceCache], fit: dict) -> dict:
    fit_sequences = [item for item in manifest["sequences"] if item["role"] == "fit" and item["excluded"] is None]
    calibration_sequences = [item for item in manifest["sequences"] if item["role"] == "calibration" and item["excluded"] is None]
    fit_packs = [pack for item in fit_sequences if (pack := collect_sequence(item, banks[item["relative"]], fit)) is not None]
    calibration_packs = [pack for item in calibration_sequences if (pack := collect_sequence(item, banks[item["relative"]], fit)) is not None]
    if not fit_packs or not calibration_packs:
        return {"status": "no_valid_common_change_signal", "selected": np.zeros(0, dtype=bool), "rank": 0}
    features, target, weights, camera_ids = level_design(fit_packs)
    ridge = fit_shared_ridge(features, target, weights, l2=0.01, std_floor=1e-8)
    coefficient = ridge["coefficient"]
    delta, delta_weights = flatten_delta(calibration_packs)
    correlation = min_change_correlation(delta, delta_weights)
    cal_features, cal_target, cal_weights, cal_cameras = level_design(calibration_packs)
    level_prediction = cal_features @ coefficient + ridge["intercept"]
    level_r2 = per_camera_r2(cal_target, level_prediction, cal_weights, cal_cameras, delta.shape[1])
    pred_d, tgt_d, w_d, cam_d = delta_design(calibration_packs, coefficient)
    delta_r2 = per_camera_r2(tgt_d, pred_d, w_d, cam_d, delta.shape[1])
    min_level = np.min(level_r2, axis=0)
    min_delta = np.min(delta_r2, axis=0)
    fit_variance = np.asarray(fit["component_variance"], dtype=np.float64)
    median_variance = float(np.median(fit_variance)) if fit_variance.size else 0.0
    component_variance = np.array(
        [
            float(np.sum(delta_weights * np.mean(delta[:, :, component] ** 2, axis=1)))
            for component in range(delta.shape[-1])
        ]
    )
    variance_ok = component_variance >= 1e-6 * median_variance
    subject_ids = sorted({pack["subject_index"] for pack in calibration_packs})
    subject_ok = np.ones(delta.shape[-1], dtype=bool)
    subject_reports = {}
    for subject in subject_ids:
        subset = [pack for pack in calibration_packs if pack["subject_index"] == subject]
        sub_delta, sub_weights = flatten_delta(subset)
        sub_corr = min_change_correlation(sub_delta, sub_weights)
        sub_features, sub_target, sub_w, sub_cam = level_design(subset)
        sub_level = np.min(per_camera_r2(sub_target, sub_features @ coefficient + ridge["intercept"], sub_w, sub_cam, delta.shape[1]), axis=0)
        sub_pred, sub_tgt, sub_wd, sub_cd = delta_design(subset, coefficient)
        sub_delta_r2 = np.min(per_camera_r2(sub_tgt, sub_pred, sub_wd, sub_cd, delta.shape[1]), axis=0)
        subject_ok &= (sub_corr > 0) & (sub_level > 0) & (sub_delta_r2 > 0)
        subject_reports[str(subject)] = {
            "min_correlation": sub_corr,
            "min_level_r2": sub_level,
            "min_delta_r2": sub_delta_r2,
        }
    print("bootstrap", flush=True)
    lower = bootstrap_lower(calibration_packs, ridge, repeats=1000, seed=20261129)
    print("surrogates", flush=True)
    observed_slots = _slot_correlation(np.concatenate([pack["slots"] for pack in calibration_packs], axis=0))
    surrogate = surrogate_p_values(calibration_packs, observed_slots, repeats=1999, seed=20261129)
    holm = holm_mask(surrogate["combined"], alpha=0.05)
    numeric = (correlation >= 0.3) & (min_level >= 0.25) & (min_delta > 0) & variance_ok & subject_ok
    numeric &= (lower["correlation"] > 0) & (lower["level_r2"] > 0) & (lower["delta_r2"] > 0)
    selected = numeric & holm
    return {
        "status": "signal_pass" if bool(np.any(selected)) else "no_valid_common_change_signal",
        "correlation": correlation,
        "min_level_r2": min_level,
        "min_delta_r2": min_delta,
        "level_r2_by_camera": level_r2,
        "delta_r2_by_camera": delta_r2,
        "variance_ok": variance_ok,
        "subject_ok": subject_ok,
        "bootstrap_lower": lower,
        "surrogate_p": surrogate["combined"],
        "holm": holm,
        "selected": selected,
        "subjects": subject_reports,
        "ridge_input_keep": int(ridge["input_keep"].sum()),
        "calibration_variance_note": "component energy is the weighted mean square of projected calibration deltas; surrogate_projection is the frozen target-fit map, not a refit",
        "surrogate_projection": "frozen_target_fit_map",
        "calibration_component_energy": component_variance,
    }


def main() -> None:
    manifest = read_json(MANIFEST)
    fit = load_change_fit()
    needed = [
        item["relative"]
        for item in manifest["sequences"]
        if item["role"] in {"fit", "calibration"} and item["excluded"] is None
    ]
    banks = {relative: SequenceCache(relative) for relative in needed}
    result = evaluate(manifest, banks, fit)
    payload = jsonable(result)
    payload["selected_indices"] = [int(index) for index, flag in enumerate(result["selected"]) if flag]
    payload["rank"] = len(payload["selected_indices"])
    write_json(TARGET_DIR / "calibration.json", payload)
    write_json(
        TARGET_DIR / "selected_modes.json",
        {"status": payload["status"], "indices": payload["selected_indices"], "rank": payload["rank"]},
    )
    print(payload["status"], "rank", payload["rank"])


if __name__ == "__main__":
    main()
