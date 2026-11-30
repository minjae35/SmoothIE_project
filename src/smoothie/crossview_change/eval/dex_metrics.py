"""DexYCB pilot metrics. Camera and hand labels never enter the encoder loss."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from smoothie.crossview_change.eval.geometry import read_object_joints
from smoothie.crossview_change.eval.readout import effective_rank, fit_logistic, mean_variance, predict_logistic, project_readouts
from smoothie.crossview_change.eval.statistics import paired_bootstrap
from smoothie.crossview_change.features.bank import SequenceCache
from smoothie.crossview_change.objectives.relational import batch_layout, loss_from_cached, upper_group_masks
from smoothie.crossview_change.paths import DEX_ROOT
from smoothie.crossview_change.spec import SERIALS, TRAIN_CAMERAS
from smoothie.crossview_change.train_projection import load_kernel, quartet_frames


PROBE_CAMERAS = (0, 2, 5)


def _center_rows(bank: SequenceCache, camera: int, frame: int) -> tuple[np.ndarray, np.ndarray]:
    return bank.shift(camera, frame, 0)


def _states(bank: SequenceCache, cameras: tuple[int, ...]) -> list[int]:
    return [int(frame) for frame in bank.frames if all(bank.usable(camera, int(frame)) for camera in cameras)]


def _uniform(frames: list[int], count: int) -> list[int]:
    if len(frames) <= count:
        return frames
    chosen = np.linspace(0, len(frames) - 1, count)
    return [frames[int(round(index))] for index in dict.fromkeys(int(round(item)) for item in chosen)]


def collect_embeddings(sequences: list[dict], weight: np.ndarray, cameras: tuple[int, ...]) -> dict[str, dict[str, np.ndarray]]:
    """One center embedding per usable (sequence, frame, camera)."""
    stored = {name: [] for name in ("concat", "cls", "patch")}
    keys = []
    for sequence in sequences:
        if sequence["excluded"] is not None:
            continue
        bank = SequenceCache(sequence["relative"])
        frames = _states(bank, cameras)
        if not frames:
            continue
        cls_rows, patch_rows, row_keys = [], [], []
        for frame in frames:
            for camera in cameras:
                cls, patch = _center_rows(bank, camera, frame)
                cls_rows.append(cls)
                patch_rows.append(patch)
                row_keys.append((sequence["relative"], frame, camera))
        projected = project_readouts(np.stack(cls_rows), np.stack(patch_rows), weight)
        for name in stored:
            stored[name].append(projected[name])
        keys.extend(row_keys)
    return {
        name: {"values": np.concatenate(rows, axis=0), "keys": keys}
        for name, rows in stored.items()
        if rows
    }


def _pair_mean(values: np.ndarray, keys: list[tuple], camera_set: tuple[int, ...]) -> dict[str, float]:
    """Mean squared distance for same-state camera pairs and 18-frame pairs, by sequence."""
    index = {(relative, frame, camera): row for row, (relative, frame, camera) in enumerate(keys)}
    by_sequence: dict[str, dict[str, list[float]]] = {}
    cameras_of: dict[tuple[str, int], list[int]] = {}
    for relative, frame, camera in keys:
        if camera not in camera_set:
            continue
        cameras_of.setdefault((relative, frame), []).append(camera)
    for (relative, frame), cameras in cameras_of.items():
        bucket = by_sequence.setdefault(relative, {"view": [], "time": []})
        present = [camera for camera in cameras if camera in camera_set]
        for left_i, left in enumerate(present):
            for right in present[left_i + 1 :]:
                a = values[index[(relative, frame, left)]]
                b = values[index[(relative, frame, right)]]
                bucket["view"].append(float(np.sum((a - b) ** 2)))
        for camera in present:
            other = frame + 18
            if (relative, other, camera) in index:
                a = values[index[(relative, frame, camera)]]
                b = values[index[(relative, other, camera)]]
                bucket["time"].append(float(np.sum((a - b) ** 2)))
    view, time, ratio = [], [], []
    names = []
    for relative, bucket in by_sequence.items():
        if not bucket["view"] or not bucket["time"]:
            continue
        view_mean = float(np.mean(bucket["view"]))
        time_mean = float(np.mean(bucket["time"]))
        if time_mean <= 1e-12:
            continue
        names.append(relative)
        view.append(view_mean)
        time.append(time_mean)
        ratio.append(view_mean / time_mean)
    return {
        "sequence": names,
        "view": np.asarray(view, dtype=np.float64),
        "time": np.asarray(time, dtype=np.float64),
        "ratio": np.asarray(ratio, dtype=np.float64),
    }


def compare_smoothness(proposed: dict, baseline: dict) -> dict:
    shared = [name for name in proposed["sequence"] if name in set(baseline["sequence"])]
    left = {name: index for index, name in enumerate(proposed["sequence"])}
    right = {name: index for index, name in enumerate(baseline["sequence"])}
    view = np.asarray([proposed["view"][left[name]] - baseline["view"][right[name]] for name in shared])
    ratio = np.asarray([proposed["ratio"][left[name]] - baseline["ratio"][right[name]] for name in shared])
    clusters = np.arange(len(shared))
    return {
        "camera_distance_vs_single": paired_bootstrap(view, clusters),
        "rview_vs_single": paired_bootstrap(ratio, clusters),
        "view_mean": float(np.mean([proposed["view"][left[name]] for name in shared])),
        "time_mean": float(np.mean([proposed["time"][left[name]] for name in shared])),
        "ratio_mean": float(np.mean([proposed["ratio"][left[name]] for name in shared])),
        "baseline_view_mean": float(np.mean([baseline["view"][right[name]] for name in shared])),
        "baseline_time_mean": float(np.mean([baseline["time"][right[name]] for name in shared])),
        "sequences": len(shared),
    }


def preservation(values: np.ndarray, frozen_values: np.ndarray) -> dict:
    return {
        "variance_ratio": mean_variance(values) / mean_variance(frozen_values),
        "rank_ratio": effective_rank(values) / effective_rank(frozen_values),
        "variance": mean_variance(values),
        "rank": effective_rank(values),
        "frozen_variance": mean_variance(frozen_values),
        "frozen_rank": effective_rank(frozen_values),
    }


def _label_path(relative: str, camera: int, frame: int) -> Path:
    subject, sequence = relative.split("/", 1)
    return DEX_ROOT / subject / sequence / SERIALS[camera] / f"labels_{frame:06d}.npz"


def hand_errors(sequences: list[dict], weight: np.ndarray, cameras: tuple[int, ...]) -> dict[str, np.ndarray]:
    per_sequence = []
    names = []
    for sequence in sequences:
        if sequence["excluded"] is not None:
            continue
        bank = SequenceCache(sequence["relative"])
        errors = []
        for frame in _states(bank, cameras):
            for camera in cameras:
                joints = read_object_joints(_label_path(sequence["relative"], camera, frame), int(sequence["ycb_grasp_ind"]))
                if joints is None:
                    continue
                cls, patch = _center_rows(bank, camera, frame)
                # The caller supplies predictions aligned later. Store features and joints instead.
                errors.append((cls, patch, joints))
        if not errors:
            continue
        cls = np.stack([item[0] for item in errors])
        patch = np.stack([item[1] for item in errors])
        joints = np.stack([item[2] for item in errors])
        per_sequence.append((sequence["relative"], project_readouts(cls, patch, weight), joints))
        names.append(sequence["relative"])
    return {"rows": per_sequence, "sequence": names}


def fit_hand_probe(rows: list[tuple], readout: str, lam: float = 0.01) -> dict:
    features = np.concatenate([item[1][readout] for item in rows], axis=0)
    target = np.concatenate([item[2].reshape(len(item[2]), -1) for item in rows], axis=0)
    from smoothie.crossview_change.targets.linalg import fit_shared_ridge

    weights = np.ones(len(features), dtype=np.float64)
    model = fit_shared_ridge(features, target, weights, l2=lam)
    return model


def sequence_mpjpe(rows: list[tuple], readout: str, model: dict) -> dict[str, np.ndarray]:
    from smoothie.crossview_change.targets.linalg import predict_ridge

    names, scores = [], []
    for relative, projected, joints in rows:
        prediction = predict_ridge(projected[readout], model).reshape(len(joints), 21, 3)
        mpjpe = np.linalg.norm(prediction - joints, axis=2).mean(axis=1).mean()
        names.append(relative)
        scores.append(float(mpjpe))
    return {"sequence": names, "mpjpe": np.asarray(scores, dtype=np.float64)}


def relative_mpjpe(proposed: dict, frozen: dict) -> dict:
    order = {name: index for index, name in enumerate(frozen["sequence"])}
    shared = [name for name in proposed["sequence"] if name in order]
    left = {name: index for index, name in enumerate(proposed["sequence"])}
    relative = np.asarray(
        [
            (proposed["mpjpe"][left[name]] - frozen["mpjpe"][order[name]]) / frozen["mpjpe"][order[name]]
            for name in shared
        ]
    )
    return paired_bootstrap(relative, np.arange(len(shared)))


def object_bundles(sequences: list[dict], weight: np.ndarray, readout: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features, labels, clusters = [], [], []
    for sequence in sequences:
        if sequence["excluded"] is not None:
            continue
        bank = SequenceCache(sequence["relative"])
        frames = _uniform(_states(bank, PROBE_CAMERAS), 10)
        if len(frames) < 1:
            continue
        for frame in frames:
            rows = project_readouts(
                np.stack([_center_rows(bank, camera, frame)[0] for camera in PROBE_CAMERAS]),
                np.stack([_center_rows(bank, camera, frame)[1] for camera in PROBE_CAMERAS]),
                weight,
            )
            view = rows[readout].mean(axis=0)
            view = view / max(float(np.linalg.norm(view)), 1e-8)
            features.append(view)
            labels.append(int(sequence["grasp_ycb_id"]))
            clusters.append(sequence["relative"])
    return np.stack(features).astype(np.float32), np.asarray(labels), np.asarray(clusters)


def object_accuracy(fit_sequences: list[dict], val_sequences: list[dict], weight: np.ndarray, readout: str) -> dict:
    fit_x, fit_y, _ = object_bundles(fit_sequences, weight, readout)
    val_x, val_y, val_cluster = object_bundles(val_sequences, weight, readout)
    classes = sorted(set(fit_y.tolist()) | set(val_y.tolist()))
    mapping = {label: index for index, label in enumerate(classes)}
    model = fit_logistic(fit_x, np.asarray([mapping[int(label)] for label in fit_y]), len(classes), lam=0.01, device="cuda:0")
    prediction = predict_logistic(val_x, model)
    correct = prediction == np.asarray([mapping[int(label)] for label in val_y])
    unseen = ~np.isin(val_y, fit_y)
    correct = correct & ~unseen
    per_sequence = []
    names = []
    for sequence in dict.fromkeys(val_cluster.tolist()):
        chosen = val_cluster == sequence
        names.append(sequence)
        per_sequence.append(float(correct[chosen].mean()))
    return {
        "accuracy": float(np.mean(per_sequence)),
        "sequence": names,
        "correct": np.asarray(per_sequence, dtype=np.float64),
        "classes": len(classes),
        "fit_classes": int(len(set(fit_y.tolist()))),
        "converged": model["converged"],
        "grad_norm": model["grad_norm"],
    }


def target_mse(sequences: list[dict], weight: np.ndarray, alpha: float, kernel: dict, device: torch.device) -> dict:
    usable = [item for item in sequences if item["excluded"] is None and item["sampled"]]
    layout = batch_layout()
    masks = [torch.as_tensor(mask, device=device) for mask in upper_group_masks(layout)]
    state_index = torch.as_tensor(layout["state"], device=device, dtype=torch.long)
    parameter = torch.tensor(weight, dtype=torch.float32, device=device)
    losses = []
    used = 0
    for start in range(0, len(usable) - len(usable) % 8, 8):
        group = usable[start : start + 8]
        cls_rows, patch_rows, teacher_rows, shared = [], [], [], []
        image_ok = True
        for sequence in group:
            bank = SequenceCache(sequence["relative"])
            frames = quartet_frames(sequence["sampled"][0])
            if any(frame not in kernel[sequence["relative"]] or not all(bank.usable(camera, frame) for camera in (0, 2)) for frame in frames):
                image_ok = False
                break
            for frame in frames:
                shared.append(kernel[sequence["relative"]][frame])
                for camera in (0, 2):
                    cls, patch = bank.shift(camera, frame, 0)
                    cls_rows.append(cls)
                    patch_rows.append(patch)
                    teacher_rows.append(bank.q(camera, frame))
        if not image_ok or len(cls_rows) != 64:
            continue
        loss = loss_from_cached(
            torch.as_tensor(np.stack(cls_rows), device=device),
            torch.as_tensor(np.stack(patch_rows), device=device),
            parameter,
            torch.as_tensor(np.stack(teacher_rows), device=device),
            torch.as_tensor(np.stack(shared), device=device),
            state_index,
            alpha,
            masks,
        )
        losses.append(float(loss.detach().cpu()))
        used += 8
    if not losses:
        raise RuntimeError("validation target MSE had no complete batch")
    return {"mse": float(np.mean(losses)), "sequences": used, "batches": len(losses)}


def load_arm_kernel(arm: str) -> tuple[dict, float]:
    return load_kernel(arm)
