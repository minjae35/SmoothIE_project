"""AdamW feasibility check. No checkpoint is written.

The question is whether a 5° distance step can be accepted under the
constraints the earlier pilots broke: turning, rank, variance, and the
frozen similarity geometry. The check uses ABO train spins only.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from smoothie.data.pairs import _crop  # noqa: E402
from smoothie.data.store import load_spin_buckets  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.smoothie import SmoothIE, normalize_uint8  # noqa: E402
from train_smoothie import catalog  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "feasible_direction.json"
SEED = 0
UPDATE_SPINS = 8
HOLDOUT_SPINS = 16
TRIPLETS_PER_SPIN = 4
MAX_STEPS = 8
LR = 1e-5
REL_EPS = 0.005
TURN_SLACK = 0.01
STEP_FLOOR = 0.90
CROSS_SLACK = 0.01
ALPHAS = (1.0, 0.5, 0.25, 0.125, 0.0625)


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def small_triplets(spin: dict) -> list[tuple[int, int, int]]:
    edges = {(int(pair[0]), int(pair[1])) for pair in spin["near"]}
    found = []
    for left, right in edges:
        if (right - left) % 72 != 1:
            continue
        third = (right + 1) % 72
        if (right, third) in edges:
            found.append((left, right, third))
    return sorted(found)


def choose_spins(spins: list[dict]) -> tuple[list[dict], list[dict], dict]:
    buckets = load_spin_buckets()
    val_ids = {spin_id for spin_id, kind in buckets.items() if kind == "val"}
    subset = sorted(path.stem for path in (ROOT / "outputs" / "frozen_baseline" / "abo_cache").glob("*.npz"))[:80]
    train_ids = [spin["spin_id"] for spin in spins]
    usable = [spin for spin in spins if small_triplets(spin)]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(usable))
    picked = [usable[int(index)] for index in order]
    update = picked[:UPDATE_SPINS]
    holdout = picked[UPDATE_SPINS : UPDATE_SPINS + HOLDOUT_SPINS]
    info = {
        "catalog_spins": len(spins),
        "spins_with_small_triplets": len(usable),
        "train_val_overlap": len(set(train_ids) & val_ids),
        "train_subset80_overlap": len(set(train_ids) & set(subset)),
        "update_holdout_overlap": len({spin["spin_id"] for spin in update} & {spin["spin_id"] for spin in holdout}),
        "labels_in_catalog": sorted(spins[0].keys()),
        "identity_unit": "spin_id",
        "viewpoint_unit": "azimuth index, 5 degrees",
        "product_type_in_training_catalog": "product_type" in spins[0],
        "group_id_in_training_catalog": "group_id" in spins[0],
    }
    return update, holdout, info


def spaced(triplets: list[tuple[int, int, int]], count: int) -> list[tuple[int, int, int]]:
    if len(triplets) <= count:
        return triplets
    indexes = np.linspace(0, len(triplets) - 1, count)
    return [triplets[int(index)] for index in indexes]


def load_split(spins: list[dict]) -> dict:
    images = {}
    triplets = []
    for spin in spins:
        chosen = spaced(small_triplets(spin), TRIPLETS_PER_SPIN)
        for azimuths in chosen:
            keys = []
            for azimuth in azimuths:
                key = f"{spin['spin_id']}:{azimuth}"
                if key not in images:
                    images[key] = torch.from_numpy(_crop(spin["spin_id"], azimuth, spin["square"])).permute(2, 0, 1).contiguous()
                keys.append(key)
            triplets.append({"spin_id": spin["spin_id"], "keys": keys, "azimuths": list(azimuths)})
    return {"images": images, "triplets": triplets}


def encode(model: SmoothIE, images: dict[str, torch.Tensor], device: torch.device) -> dict[str, np.ndarray]:
    keys = list(images)
    features = {}
    was = model.training
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(keys), 64):
            chunk = keys[start : start + 64]
            tensor = torch.stack([images[key] for key in chunk])
            encoded = model.embed(normalize_uint8(tensor, device)).float().cpu().numpy()
            features.update(zip(chunk, encoded))
    if was:
        model.train()
    return features


def _unit_rows(features: dict[str, np.ndarray], keys: list[str]) -> np.ndarray:
    matrix = np.stack([features[key] for key in keys]).astype(np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def measure(features: dict[str, np.ndarray], frozen: dict[str, np.ndarray], packed: dict) -> dict:
    keys = list(packed["images"])
    student = _unit_rows(features, keys)
    teacher = _unit_rows(frozen, keys)
    distances = []
    angles = []
    step_norms = []
    by_spin: dict[str, list[np.ndarray]] = {}
    azimuths = []
    spin_ids = []
    seen = set()
    pose_features = []
    pose_teacher = []
    key_index = {key: index for index, key in enumerate(keys)}
    for triplet in packed["triplets"]:
        views = _unit_rows(features, triplet["keys"])
        distances.append(float(1.0 - np.dot(views[0], views[1])))
        distances.append(float(1.0 - np.dot(views[1], views[2])))
        step_a = views[1] - views[0]
        step_b = views[2] - views[1]
        norm_a = float(np.linalg.norm(step_a))
        norm_b = float(np.linalg.norm(step_b))
        step_norms.extend((norm_a, norm_b))
        cosine = float(np.dot(step_a, step_b) / max(norm_a, 1e-6) / max(norm_b, 1e-6))
        angles.append(float(np.arccos(np.clip(cosine, -1.0, 1.0))))
        for key, azimuth in zip(triplet["keys"], triplet["azimuths"]):
            if key in seen:
                continue
            seen.add(key)
            row = student[key_index[key]]
            by_spin.setdefault(triplet["spin_id"], []).append(row)
            pose_features.append(row)
            pose_teacher.append(teacher[key_index[key]])
            azimuths.append(azimuth * 5.0 * np.pi / 180.0)
            spin_ids.append(triplet["spin_id"])
    centroids = []
    for rows in by_spin.values():
        stacked = np.stack(rows)
        centroid = stacked.mean(axis=0)
        centroids.append(centroid / max(np.linalg.norm(centroid), 1e-12))
    centroid_matrix = np.stack(centroids)
    cross = centroid_matrix @ centroid_matrix.T
    off = cross[~np.eye(len(centroids), dtype=bool)]
    stats = collapse_stats(np.stack([features[key] for key in keys]))
    return {
        "distance": float(np.mean(distances)),
        "turning": float(np.mean(angles)),
        "step_norm": float(np.mean(step_norms)),
        "relational_mae": float(np.mean(np.abs(student @ student.T - teacher @ teacher.T))),
        "match_cosine": float(np.mean(np.sum(student * teacher, axis=1))),
        "cross_spin_cosine": float(np.mean(off)),
        "normalized_effective_rank": stats.get("normalized_effective_rank"),
        "effective_rank": stats.get("effective_rank"),
        "mean_variance": stats.get("mean_variance"),
        "pose_r2": pose_r2(np.stack(pose_features), np.asarray(azimuths), spin_ids, np.stack(pose_teacher)),
        "n_images": len(keys),
        "n_triplets": len(packed["triplets"]),
    }


def pose_r2(features: np.ndarray, angles: np.ndarray, spin_ids: list[str], basis_source: np.ndarray) -> float | None:
    spins = sorted(set(spin_ids))
    if len(spins) < 4:
        return None
    fit = set(spins[: len(spins) // 2])
    train = np.asarray([spin in fit for spin in spin_ids])
    if train.sum() < 8 or (~train).sum() < 8:
        return None
    basis = _pca_basis(basis_source[train], 16)
    target = np.stack([np.sin(angles), np.cos(angles)], axis=1)
    x_train = features[train] @ basis
    x_test = features[~train] @ basis
    prediction = _ridge(x_train, target[train], x_test, alpha=1.0)
    residual = target[~train] - prediction
    total = target[~train] - target[~train].mean(axis=0, keepdims=True)
    denom = float(np.sum(total ** 2))
    if denom <= 1e-12:
        return None
    return float(1.0 - np.sum(residual ** 2) / denom)


def _pca_basis(features: np.ndarray, rank: int) -> np.ndarray:
    centered = features - features.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return vt[: min(rank, len(vt))].T


def _ridge(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> np.ndarray:
    mean = x_train.mean(axis=0, keepdims=True)
    train = x_train - mean
    test = x_test - mean
    gram = train.T @ train + alpha * np.eye(train.shape[1])
    weight = np.linalg.solve(gram, train.T @ y_train)
    return test @ weight


def batch_pass(current: dict, reference: dict) -> bool:
    rank = current["normalized_effective_rank"]
    variance = current["mean_variance"]
    return bool(
        current["turning"] <= reference["turning"] + TURN_SLACK
        and current["step_norm"] >= STEP_FLOOR * reference["step_norm"]
        and current["relational_mae"] <= REL_EPS
        and current["cross_spin_cosine"] <= reference["cross_spin_cosine"] + CROSS_SLACK
        and rank is not None
        and reference["normalized_effective_rank"] is not None
        and rank >= 0.9 * reference["normalized_effective_rank"]
        and variance is not None
        and variance >= 0.9 * reference["mean_variance"]
    )


def holdout_pass(current: dict, reference: dict) -> bool:
    improved = current["distance"] <= reference["distance"] - 0.001 and current["turning"] <= reference["turning"]
    return improved and batch_pass(current, reference) and current["pose_r2"] is not None and current["pose_r2"] >= reference["pose_r2"] - 0.05


def clone_state(model: SmoothIE) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def restore_state(model: SmoothIE, state: dict) -> None:
    model.load_state_dict(state)


def encoder_parameters(model: SmoothIE) -> list[torch.nn.Parameter]:
    parameters = [parameter for block in model.backbone.blocks[10:] for parameter in block.parameters()]
    parameters.extend(model.backbone.norm.parameters())
    return parameters


def forward_triplets(model: SmoothIE, packed: dict, device: torch.device) -> torch.Tensor:
    triplets = packed["triplets"]
    frames = []
    for triplet in triplets:
        for key in triplet["keys"]:
            frames.append(packed["images"][key])
    tensor = torch.stack(frames)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        encoded = model.encode_cls(normalize_uint8(tensor, device))
    return encoded.float().view(len(triplets), 3, -1)


def distance_loss(features: torch.Tensor) -> torch.Tensor:
    unit = F.normalize(features, dim=-1)
    first = 1.0 - (unit[:, 0] * unit[:, 1]).sum(dim=-1)
    second = 1.0 - (unit[:, 1] * unit[:, 2]).sum(dim=-1)
    return 0.5 * (first + second).mean()


def turning_loss(features: torch.Tensor) -> torch.Tensor:
    unit = F.normalize(features, dim=-1)
    step_a = unit[:, 1] - unit[:, 0]
    step_b = unit[:, 2] - unit[:, 1]
    cosine = (step_a * step_b).sum(dim=-1) / step_a.norm(dim=-1).clamp_min(1e-6) / step_b.norm(dim=-1).clamp_min(1e-6)
    return torch.acos(cosine.clamp(-1.0 + 1e-4, 1.0 - 1e-4)).mean()


def run_control(model, update, holdout, frozen_update, frozen_holdout, device, kind: str) -> list[dict]:
    parameters = encoder_parameters(model)
    for parameter in model.projector.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.0)
    rows = []
    model.train()
    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        features = forward_triplets(model, update, device)
        loss = distance_loss(features) if kind == "cosine" else turning_loss(features)
        loss.backward()
        optimizer.step()
        if step in (1, 4, MAX_STEPS):
            current = measure(encode(model, holdout["images"], device), frozen_holdout, holdout)
            current["step"] = step
            current["train_loss"] = float(loss.detach())
            rows.append(current)
    return rows


def run_constrained(model, update, holdout, frozen_update, frozen_holdout, device) -> dict:
    parameters = encoder_parameters(model)
    for parameter in model.projector.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.0)
    reference = measure(frozen_update, frozen_update, update)
    accepted = []
    rejected = None
    model.train()
    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        features = forward_triplets(model, update, device)
        loss = distance_loss(features)
        loss.backward()
        saved_weights = clone_state(model)
        saved_opt = copy.deepcopy(optimizer.state_dict())
        grads = [parameter.grad.detach().clone() if parameter.grad is not None else None for parameter in parameters]
        chosen = None
        full_step = None
        for alpha in ALPHAS:
            restore_state(model, saved_weights)
            optimizer.load_state_dict(saved_opt)
            for parameter, grad in zip(parameters, grads):
                parameter.grad = None if grad is None else grad * alpha
            optimizer.step()
            batch = measure(encode(model, update["images"], device), frozen_update, update)
            if alpha == 1.0:
                full_step = batch
            if batch_pass(batch, reference) and batch["distance"] < reference["distance"]:
                chosen = {"alpha": alpha, "batch": batch, "train_loss": float(loss.detach())}
                break
        if chosen is None:
            restore_state(model, saved_weights)
            optimizer.load_state_dict(saved_opt)
            rejected = {"step": step, "reason": "no_alpha_met_batch_constraints", "full_step_batch": full_step}
            break
        hold = measure(encode(model, holdout["images"], device), frozen_holdout, holdout)
        accepted.append({"step": step, **chosen, "holdout": hold})
    final = measure(encode(model, holdout["images"], device), frozen_holdout, holdout)
    return {"accepted": accepted, "rejected": rejected, "final_holdout": final}


def main() -> None:
    device = torch.device("cuda:0")
    spins = catalog()["spins"]
    update_spins, holdout_spins, info = choose_spins(spins)
    update = load_split(update_spins)
    holdout = load_split(holdout_spins)
    model = SmoothIE().to(device)
    initial = clone_state(model)
    frozen_update = encode(model, update["images"], device)
    frozen_holdout = encode(model, holdout["images"], device)
    baseline = measure(frozen_holdout, frozen_holdout, holdout)
    controls = {}
    for kind in ("cosine", "turning"):
        restore_state(model, initial)
        controls[kind] = run_control(model, update, holdout, frozen_update, frozen_holdout, device, kind)
    restore_state(model, initial)
    constrained = run_constrained(model, update, holdout, frozen_update, frozen_holdout, device)
    justified = any(holdout_pass(row["holdout"], baseline) for row in constrained["accepted"])
    report = {
        "seed": SEED,
        "lr": LR,
        "weight_decay": 0.0,
        "max_steps": MAX_STEPS,
        "constraints": {
            "relational_mae": REL_EPS,
            "turning_slack": TURN_SLACK,
            "step_norm_floor": STEP_FLOOR,
            "cross_spin_cosine_slack": CROSS_SLACK,
            "rank_and_variance_floor": 0.9,
            "pose_r2_drop_limit": 0.05,
            "required_distance_drop": 0.001,
        },
        "split": info,
        "update_spins": [spin["spin_id"] for spin in update_spins],
        "holdout_spins": [spin["spin_id"] for spin in holdout_spins],
        "frozen_holdout": baseline,
        "controls": controls,
        "constrained": constrained,
        "pilot_justified": justified,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_plain(report), indent=2) + "\n")
    print(json.dumps(_plain({
        "pilot_justified": justified,
        "split": info,
        "frozen": baseline,
        "cosine_step8": controls["cosine"][-1],
        "turning_step8": controls["turning"][-1],
        "constrained_accepted": len(constrained["accepted"]),
        "constrained_rejected": constrained["rejected"],
        "constrained_final": constrained["final_holdout"],
    }), indent=2), flush=True)


if __name__ == "__main__":
    main()
