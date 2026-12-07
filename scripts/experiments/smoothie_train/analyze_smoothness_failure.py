"""Audit why Temporal VICReg increased ABO 5° distance. No training.

Writes outputs/smoothie_analysis/failure.json. Does not modify checkpoints,
train.log, comparison.json, or the validation caches.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_frozen_baseline import OUT as BASELINE_OUT, _protocol_from_cache  # noqa: E402
from smoothie.engine.benchmarks import evaluate_abo  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import SmoothIE, normalize_uint8  # noqa: E402

ANALYSIS = ROOT / "outputs" / "smoothie_analysis"
SUBSET_SPINS = 80
GRAD_PAIRS = 32


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().tolist()
    return value


def loss_history() -> dict:
    rows = []
    for line in (ROOT / "outputs" / "smoothie_train" / "train.log").read_text().splitlines():
        record = json.loads(line)
        if record.get("record") == "epoch":
            invariance = float(record["invariance"])
            variance = float(record["variance"])
            covariance = float(record["covariance"])
            weighted = {
                "invariance": 25.0 * invariance,
                "variance": 25.0 * variance,
                "covariance": covariance,
            }
            total = sum(weighted.values())
            rows.append(
                {
                    "epoch": int(record["epoch"]),
                    "invariance": invariance,
                    "variance": variance,
                    "covariance": covariance,
                    "weighted": weighted,
                    "share": {name: value / total for name, value in weighted.items()},
                }
            )
    return {"epochs": rows, "first": rows[0], "last": rows[-1]}


def subset_protocol() -> tuple[dict, list[str]]:
    protocol = _protocol_from_cache()
    chosen = []
    for path in sorted((BASELINE_OUT / "abo_cache").glob("*.npz")):
        chosen.append(path.stem)
        if len(chosen) == SUBSET_SPINS:
            break
    chosen_set = set(chosen)
    groups = []
    for group in protocol["groups"]:
        spins = [spin for spin in group["spins"] if spin["spin_id"] in chosen_set]
        if spins:
            groups.append({**group, "spins": spins})
    return {"split": "val", "groups": groups}, chosen


def load_subset_images(spin_ids: list[str]) -> dict[str, np.ndarray]:
    images = {}
    for spin_id in spin_ids:
        with np.load(BASELINE_OUT / "abo_cache" / f"{spin_id}.npz") as data:
            for image, azimuth in zip(data["fixed"], data["fixed_az"].astype(int)):
                images[f"{spin_id}:{int(azimuth)}"] = np.array(image, dtype=np.uint8, copy=True)
    return images


def encode_cls(model: SmoothIE, images: dict[str, np.ndarray], device: torch.device) -> dict[str, np.ndarray]:
    keys = list(images)
    features = {}
    for start in range(0, len(keys), 128):
        chunk = keys[start : start + 128]
        tensor = torch.from_numpy(np.stack([images[key] for key in chunk])).permute(0, 3, 1, 2).contiguous()
        encoded = model.embed(normalize_uint8(tensor, device)).float().cpu().numpy()
        features.update(zip(chunk, encoded))
    return features


def encode_projector(model: SmoothIE, images: dict[str, np.ndarray], device: torch.device) -> dict[str, np.ndarray]:
    keys = list(images)
    features = {}
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(keys), 128):
            chunk = keys[start : start + 128]
            tensor = torch.from_numpy(np.stack([images[key] for key in chunk])).permute(0, 3, 1, 2).contiguous()
            _cls, projected = model(normalize_uint8(tensor, device))
            features.update(zip(chunk, projected.float().cpu().numpy()))
    if was_training:
        model.train()
    return features


def pair_geometry(features: dict[str, np.ndarray], protocol: dict, offset: int, name: str) -> dict:
    cosine = []
    euclidean = []
    norms = []
    for group in protocol["groups"]:
        for spin in group["spins"]:
            for pair in spin["pairs"]:
                if int(pair["offset"]) != offset or pair["bin"] != name:
                    continue
                left = np.asarray(features[pair["key_a"]], dtype=np.float64)
                right = np.asarray(features[pair["key_b"]], dtype=np.float64)
                norms.append(float(np.linalg.norm(left)))
                norms.append(float(np.linalg.norm(right)))
                euclidean.append(float(np.linalg.norm(left - right)))
                left_n = left / max(np.linalg.norm(left), 1e-12)
                right_n = right / max(np.linalg.norm(right), 1e-12)
                cosine.append(float(1.0 - np.dot(left_n, right_n)))
    cosine_arr = np.asarray(cosine, dtype=np.float64)
    euclidean_arr = np.asarray(euclidean, dtype=np.float64)
    norm_arr = np.asarray(norms, dtype=np.float64)
    return {
        "n_pairs": int(len(cosine_arr)),
        "cosine_mean": float(cosine_arr.mean()),
        "cosine_p95": float(np.quantile(cosine_arr, 0.95)),
        "euclidean_mean": float(euclidean_arr.mean()),
        "feature_l2_mean": float(norm_arr.mean()),
        "feature_l2_std": float(norm_arr.std()),
    }


def smooth_summary(features: dict[str, np.ndarray], protocol: dict) -> dict:
    report = evaluate_abo(protocol, features)
    return {
        "primary_mean_d": report["primary_mean_d"],
        "primary_p95": report["curve"]["5_small"]["p95"],
        "turning_angle": report["turning_angle"],
        "turning_omitted": report["turning_omitted"],
        "turning_evaluated": report["turning_evaluated"],
        "n_groups": report["n_groups"],
        "curve_mean": {key: value["mean"] for key, value in report["curve"].items()},
    }


def pipeline_match(model: SmoothIE, images: dict[str, np.ndarray], device: torch.device) -> dict:
    frozen = FrozenEncoder("dinov2_vitb14", str(device))
    keys = list(images)[:16]
    tensor = torch.from_numpy(np.stack([images[key] for key in keys])).permute(0, 3, 1, 2).contiguous()
    reference = frozen.encode(tensor).numpy()
    candidate = model.embed(normalize_uint8(tensor, device)).float().cpu().numpy()
    gap = np.max(np.abs(reference - candidate))
    cosine = []
    for left, right in zip(reference, candidate):
        left = left / np.linalg.norm(left)
        right = right / np.linalg.norm(right)
        cosine.append(float(1.0 - np.dot(left, right)))
    return {
        "n": len(keys),
        "max_abs": float(gap),
        "mean_cosine_distance": float(np.mean(cosine)),
        "same_normalization": True,
        "frozen_head": "Identity",
        "smoothie_vector": "normalized-block CLS",
    }


def _encoder_parameters(model: SmoothIE) -> list[torch.nn.Parameter]:
    parameters = []
    for block in model.backbone.blocks[10:]:
        parameters.extend(block.parameters())
    parameters.extend(model.backbone.norm.parameters())
    return parameters


def _flat_grad(loss: torch.Tensor, parameters: list[torch.nn.Parameter]) -> torch.Tensor:
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    pieces = []
    for parameter, grad in zip(parameters, grads):
        pieces.append(torch.zeros_like(parameter).reshape(-1) if grad is None else grad.reshape(-1))
    return torch.cat(pieces)


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.dot(left, right) / (left.norm() * right.norm()).clamp_min(1e-12))


def gradient_alignment(model: SmoothIE, images: dict[str, np.ndarray], protocol: dict, device: torch.device) -> dict:
    pairs = []
    for group in protocol["groups"]:
        for spin in group["spins"]:
            for pair in spin["pairs"]:
                if int(pair["offset"]) == 5 and pair["bin"] == "small":
                    pairs.append(pair)
                    break
            if len(pairs) == GRAD_PAIRS:
                break
        if len(pairs) == GRAD_PAIRS:
            break
    left = torch.from_numpy(np.stack([images[pair["key_a"]] for pair in pairs])).permute(0, 3, 1, 2).contiguous()
    right = torch.from_numpy(np.stack([images[pair["key_b"]] for pair in pairs])).permute(0, 3, 1, 2).contiguous()
    model.train()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        cls_left, z_left = model(normalize_uint8(left, device))
        cls_right, z_right = model(normalize_uint8(right, device))
    cls_distance = (1.0 - (F.normalize(cls_left.float(), dim=-1) * F.normalize(cls_right.float(), dim=-1)).sum(dim=-1)).mean()
    projector_distance = (1.0 - (F.normalize(z_left.float(), dim=-1) * F.normalize(z_right.float(), dim=-1)).sum(dim=-1)).mean()
    parameters = _encoder_parameters(model)
    invariance = F.mse_loss(z_left.float(), z_right.float())
    centered_left = z_left.float() - z_left.float().mean(dim=0)
    centered_right = z_right.float() - z_right.float().mean(dim=0)
    std_left = torch.sqrt(centered_left.var(dim=0, unbiased=True) + 1e-4)
    std_right = torch.sqrt(centered_right.var(dim=0, unbiased=True) + 1e-4)
    variance = torch.mean(F.relu(1.0 - std_left)) / 2 + torch.mean(F.relu(1.0 - std_right)) / 2
    width = centered_left.shape[1]
    count = centered_left.shape[0]
    cov_left = (centered_left.T @ centered_left) / (count - 1)
    cov_right = (centered_right.T @ centered_right) / (count - 1)

    def off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
        n = matrix.shape[0]
        return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    covariance = off_diagonal(cov_left).pow(2).sum().div(width) + off_diagonal(cov_right).pow(2).sum().div(width)
    named = {
        "invariance": invariance,
        "variance": variance,
        "covariance": covariance,
        "cls_cosine_distance": cls_distance,
    }
    flat = {name: _flat_grad(value, parameters) for name, value in named.items()}
    weighted = 25.0 * flat["invariance"] + 25.0 * flat["variance"] + flat["covariance"]
    target = flat["cls_cosine_distance"]
    return {
        "n_pairs": len(pairs),
        "terms": {name: float(value.detach()) for name, value in named.items()},
        "projector_cosine_distance": float(projector_distance.detach()),
        "grad_l2": {name: float(value.norm()) for name, value in flat.items()} | {"weighted_vicreg": float(weighted.norm())},
        "alignment_with_cls_distance": {
            "invariance": _cosine(flat["invariance"], target),
            "variance": _cosine(flat["variance"], target),
            "covariance": _cosine(flat["covariance"], target),
            "weighted_vicreg": _cosine(weighted, target),
        },
        "descent_dot_cls_distance": float(torch.dot(weighted, target)),
    }


def main() -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    protocol, spin_ids = subset_protocol()
    images = load_subset_images(spin_ids)
    model = SmoothIE().to(device)
    model.eval()
    match = pipeline_match(model, images, device)
    init_cls = encode_cls(model, images, device)
    init_projector = encode_projector(model, images, device)
    init_grad = gradient_alignment(model, images, protocol, device)
    payload = torch.load(ROOT / "outputs" / "smoothie_train" / "epoch_0025.pt", map_location="cpu", weights_only=False)
    if payload.get("run") != "train":
        raise RuntimeError("epoch 25 is not the training checkpoint")
    model.load_state_dict(payload["model"])
    model.eval()
    tuned_cls = encode_cls(model, images, device)
    tuned_projector = encode_projector(model, images, device)
    tuned_grad = gradient_alignment(model, images, protocol, device)
    report = {
        "subset_spins": spin_ids,
        "n_images": len(images),
        "pipeline_match": match,
        "loss_history": loss_history(),
        "init": {
            "official_smoothness": smooth_summary(init_cls, protocol),
            "cls_5_small": pair_geometry(init_cls, protocol, 5, "small"),
            "projector_5_small": pair_geometry(init_projector, protocol, 5, "small"),
            "gradient": init_grad,
        },
        "epoch_25": {
            "official_smoothness": smooth_summary(tuned_cls, protocol),
            "cls_5_small": pair_geometry(tuned_cls, protocol, 5, "small"),
            "projector_5_small": pair_geometry(tuned_projector, protocol, 5, "small"),
            "gradient": tuned_grad,
        },
    }
    (ANALYSIS / "failure.json").write_text(json.dumps(_plain(report), indent=2) + "\n")
    print(json.dumps(_plain({
        "pipeline_max_abs": match["max_abs"],
        "init_d": report["init"]["official_smoothness"]["primary_mean_d"],
        "epoch25_d": report["epoch_25"]["official_smoothness"]["primary_mean_d"],
        "init_alignment": init_grad["alignment_with_cls_distance"],
        "epoch25_alignment": tuned_grad["alignment_with_cls_distance"],
        "epoch25_terms": tuned_grad["terms"],
    }), indent=2), flush=True)


if __name__ == "__main__":
    main()
