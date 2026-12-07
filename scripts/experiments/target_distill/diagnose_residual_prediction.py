"""Diagnose the failed distillation, then test one fixed residual ridge.

The ridge predicts the optimized correction from the frozen Proposed
feature. It is not the earlier anchor/motion linear map, which never saw
these targets. No backbone update and no second regularization.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from distill_target_features import (  # noqa: E402
    FEATURE_CACHE,
    MANIFEST,
    OUT as DISTILL_OUT,
    PROPOSED_WEIGHTS,
    STAGE1_TARGET,
    encode_bank,
    load_student,
    score_candidate,
)
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows  # noqa: E402
from pilot_smooth_distill import BATCH, LR, SEED, SHIFTS, STEPS, WEIGHT_DECAY, cosine_distill, make_schedule  # noqa: E402
from pilot_whole_partial import SELECTION, official_crop, shift_white  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "residual_prediction"
RIDGE = 1.0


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
        return value

    path.write_text(json.dumps(plain(payload), indent=2) + "\n")


def unit(features: np.ndarray) -> np.ndarray:
    return features / np.linalg.norm(features, axis=-1, keepdims=True)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sum(unit(left) * unit(right), axis=-1).mean())


def ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same closed form as the existing feature ridge: center X, alpha 1, no search."""
    mean = train_x.mean(axis=0, keepdims=True)
    gram = (train_x - mean).T @ (train_x - mean) + RIDGE * np.eye(train_x.shape[1])
    weight = np.linalg.solve(gram, (train_x - mean).T @ train_y)
    return (test_x - mean) @ weight, (train_x - mean) @ weight


def residual_error(truth: np.ndarray, prediction: np.ndarray) -> dict:
    residual = truth - prediction
    total = truth - truth.mean(axis=0, keepdims=True)
    denom = float(np.sum(total ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(np.sum(residual ** 2, axis=-1)))),
        "truth_rmse": float(np.sqrt(np.mean(np.sum(truth ** 2, axis=-1)))),
        "r2": float(1.0 - np.sum(residual ** 2) / denom) if denom > 0 else None,
        "mean_residual_fraction": float(np.sum(truth.mean(axis=0) ** 2) / np.mean(np.sum(truth ** 2, axis=-1))),
    }


def batch_loss(model, device, images: list[np.ndarray], targets: np.ndarray) -> tuple[float, float | None]:
    tensor = torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous() for image in images])
    target = torch.from_numpy(targets.astype(np.float32)).to(device)
    model.zero_grad(set_to_none=True)
    student = model.encode_cls(normalize_uint8(tensor, device))
    loss = cosine_distill(student, target)
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    grad = torch.nn.utils.clip_grad_norm_(trainable, float("inf"))
    value = float(loss.detach())
    model.zero_grad(set_to_none=True)
    return value, float(grad)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    proposed_before = (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size)
    stored = np.load(DISTILL_OUT / "train_targets.npz")
    proposed = stored["proposed"].astype(np.float64)
    optimized = stored["optimized"].astype(np.float64)
    spins = [str(spin) for spin in stored["spins"]]
    manifest = json.loads(MANIFEST.read_text())
    rows = family_rows(list(manifest["families"]))
    if [row["spin_id"] for row in rows] != spins:
        raise RuntimeError("the saved train cache is not in manifest order")
    confirmation = set(json.loads((ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json").read_text())["protocol"]["confirmation_split"]["families"])
    if {row["family"] for row in rows} & confirmation or {row["family"] for row in rows} & set(choose_families()["internal_dev"]):
        raise RuntimeError("the train cache overlaps a held-out split")
    device = torch.device("cuda:0")
    model = load_student(device, True).train()
    squares = {row["spin_id"]: row["square"] for row in rows}
    probe_images = [official_crop(spin, azimuth, squares[spin]) for spin in spins[:2] for azimuth in range(72)]
    fresh = encode_bank(model, device, np.stack(probe_images).reshape(2, 72, 224, 224, 3)).astype(np.float64)
    alignment = cosine(fresh.reshape(-1, 768), proposed[:2].reshape(-1, 768))
    picks, shifts = make_schedule(proposed.shape[0] * 72)
    first = picks[0]
    first_images = [official_crop(spins[int(index) // 72], int(index) % 72, squares[spins[int(index) // 72]]) for index in first]
    shifted_images = [shift_white(image, *SHIFTS[int(shift)]) for image, shift in zip(first_images, shifts[0])]
    clean_control, clean_control_grad = batch_loss(model, device, first_images, proposed.reshape(-1, 768)[first])
    clean_student, clean_student_grad = batch_loss(model, device, first_images, optimized.reshape(-1, 768)[first])
    shifted_control, shifted_control_grad = batch_loss(model, device, shifted_images, proposed.reshape(-1, 768)[first])
    shifted_student, shifted_student_grad = batch_loss(model, device, shifted_images, optimized.reshape(-1, 768)[first])
    trainable = [parameter.detach() for parameter in model.parameters() if parameter.requires_grad]
    decay_vector = torch.sqrt(sum(torch.sum((WEIGHT_DECAY * parameter) ** 2) for parameter in trainable))
    logged = {
        "student": json.loads((DISTILL_OUT / "student_train.json").read_text()),
        "control": json.loads((DISTILL_OUT / "control_train.json").read_text()),
    }
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.mul_((1.0 - LR * WEIGHT_DECAY) ** STEPS)
    decayed = encode_bank(model, device, np.stack(probe_images).reshape(2, 72, 224, 224, 3)).astype(np.float64)
    control = load_student(device, False)
    control.load_trainable(torch.load(DISTILL_OUT / "control.pt", map_location="cpu", weights_only=True)["trainable"])
    control_encoded = encode_bank(control, device, np.stack(probe_images).reshape(2, 72, 224, 224, 3)).astype(np.float64)
    del model, control
    torch.cuda.empty_cache()
    diagnosis = {
        "cache_matches_clean_proposed_encode": alignment,
        "float32_unit_error_max": float(max(np.max(np.abs(np.linalg.norm(proposed, axis=-1) - 1.0)), np.max(np.abs(np.linalg.norm(optimized, axis=-1) - 1.0)))),
        "clean_loss_before_training": {"control": clean_control, "student": clean_student},
        "shifted_loss_before_training": {"control": shifted_control, "student": shifted_student},
        "logged_first_shifted_loss": {"control": logged["control"]["loss_start"], "student": logged["student"]["loss_start"]},
        "gradient_norm": {
            "clean_control": clean_control_grad,
            "clean_student": clean_student_grad,
            "shifted_control": shifted_control_grad,
            "shifted_student": shifted_student_grad,
            "weight_decay_term": float(decay_vector),
        },
        "weight_decay_shrink_after_500": float((1.0 - LR * WEIGHT_DECAY) ** STEPS),
        "probe_cosine_to_initial_proposed": {
            "weight_decay_only": cosine(decayed.reshape(-1, 768), proposed[:2].reshape(-1, 768)),
            "trained_control": cosine(control_encoded.reshape(-1, 768), proposed[:2].reshape(-1, 768)),
        },
        "batch": BATCH,
        "optimizer": "AdamW",
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "shifts": [list(item) for item in SHIFTS],
    }
    train_delta = (optimized - proposed).reshape(-1, 768)
    train_pred, train_fit = ridge_predict(proposed.reshape(-1, 768), train_delta, proposed.reshape(-1, 768))
    dev_rows = family_rows(choose_families()["internal_dev"])
    dev_spins = [row["spin_id"] for row in dev_rows]
    if set(dev_spins) & set(spins) or {row["family"] for row in dev_rows} & confirmation:
        raise RuntimeError("internal-dev is not disjoint from the ridge fit")
    cached_proposed = load_proposed()
    payload = np.load(FEATURE_CACHE, allow_pickle=True)
    cached_frozen = {(str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64) for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])}
    proposed_dev = np.stack([[cached_proposed[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float64)
    frozen_dev = np.stack([[cached_frozen[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float64)
    target_dev = torch.load(STAGE1_TARGET, map_location="cpu", weights_only=True).numpy().astype(np.float64)
    if tuple(target_dev.shape) != proposed_dev.shape:
        raise RuntimeError("the Stage 1 target is not aligned with internal-dev")
    dev_delta = target_dev - proposed_dev
    dev_pred, _ = ridge_predict(proposed.reshape(-1, 768), train_delta, proposed_dev.reshape(-1, 768))
    dev_pred = dev_pred.reshape(proposed_dev.shape)
    train_fit = train_fit.reshape(proposed.shape)
    corrected = unit(proposed_dev + dev_pred)
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(set(dev_spins))
    windows = collect_windows(dev_rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"internal-dev window count changed: {len(windows)}")
    proposed_table = {(spin, azimuth): proposed_dev[index, azimuth] for index, spin in enumerate(dev_spins) for azimuth in range(72)}
    frozen_table = {(spin, azimuth): frozen_dev[index, azimuth] for index, spin in enumerate(dev_spins) for azimuth in range(72)}
    score = score_candidate(proposed_table, corrected.astype(np.float32), frozen_table, dev_rows, pairs, low, high, windows, dev_spins)
    zero_error = residual_error(dev_delta.reshape(-1, 768), np.zeros_like(dev_delta.reshape(-1, 768)))
    ridge_error = residual_error(dev_delta.reshape(-1, 768), dev_pred.reshape(-1, 768))
    report = {
        "backbone_trained": False,
        "ridge_alpha": RIDGE,
        "ridge_form": "center the Proposed feature, no intercept, alpha 1",
        "different_from_anchor_motion": "Anchor+Motion fit one 768x768 map by LBFGS to anchor and motion losses. This ridge is least squares to the optimized feature residual and does not use those losses.",
        "distillation": diagnosis,
        "train_residual_r2": residual_error(train_delta, train_fit.reshape(-1, 768))["r2"],
        "internal_dev_residual_error": {"zero_correction": zero_error, "ridge": ridge_error},
        "internal_dev_cosine": {
            "proposed_to_target": cosine(proposed_dev, target_dev),
            "ridge_to_target": cosine(corrected, target_dev),
            "ridge_to_proposed": cosine(corrected, proposed_dev),
        },
        "internal_dev_geometry": score,
        "improves_new_objects": bool(score["passed"] and ridge_error["rmse"] < zero_error["rmse"]),
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size) != proposed_before:
        raise RuntimeError("a protected file changed")
    write_json(OUT / "report.json", report)
    print(json.dumps({
        "alignment": round(alignment, 6),
        "clean_control": clean_control,
        "logged_control": logged["control"]["loss_start"],
        "shifted_control": shifted_control,
        "decay_cosine": report["distillation"]["probe_cosine_to_initial_proposed"]["weight_decay_only"],
        "control_cosine": report["distillation"]["probe_cosine_to_initial_proposed"]["trained_control"],
        "dev_r2": ridge_error["r2"],
        "zero_rmse": zero_error["rmse"],
        "ridge_rmse": ridge_error["rmse"],
        "passed": score["passed"],
    }), flush=True)


if __name__ == "__main__":
    main()
