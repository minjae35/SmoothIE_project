"""Gradient geometry of preservation and turning, with no weight update kept.

Uses the fixed 80-spin ABO validation subset and the initial DINOv2 CLS.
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

from analyze_smoothness_failure import subset_protocol  # noqa: E402
from eval_frozen_baseline import OUT as BASELINE_OUT  # noqa: E402
from smoothie.models.smoothie import SmoothIE, normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis"
PROBE_TRIPLETS = 32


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


def triplet_composition(protocol: dict) -> dict:
    both_small = 0
    one_small = 0
    missing = 0
    total = 0
    for group in protocol["groups"]:
        for spin in group["spins"]:
            bins = {
                (pair["key_a"], pair["key_b"]): pair["bin"]
                for pair in spin["pairs"]
                if int(pair["offset"]) == 5
            }
            for triplet in spin["triplets"]:
                left, middle, right = triplet["keys"]
                total += 1
                edges = (bins.get((left, middle)), bins.get((middle, right)))
                if None in edges:
                    missing += 1
                elif edges == ("small", "small"):
                    both_small += 1
                elif "small" in edges:
                    one_small += 1
    return {
        "triplets": total,
        "both_edges_small": both_small,
        "one_edge_small": one_small,
        "edge_not_in_5deg_pairs": missing,
    }


def load_batch(protocol: dict) -> dict[str, torch.Tensor]:
    chosen = []
    for group in protocol["groups"]:
        for spin in group["spins"]:
            if not spin["triplets"]:
                continue
            chosen.append((spin["spin_id"], spin["triplets"][0]["keys"]))
            if len(chosen) == PROBE_TRIPLETS:
                break
        if len(chosen) == PROBE_TRIPLETS:
            break
    images = {}
    order = []
    for spin_id, keys in chosen:
        with np.load(BASELINE_OUT / "abo_cache" / f"{spin_id}.npz") as data:
            present = {
                int(azimuth): np.array(image, copy=True)
                for image, azimuth in zip(data["fixed"], data["fixed_az"].astype(int))
            }
        frames = []
        for key in keys:
            azimuth = int(key.split(":")[1])
            if key not in images:
                images[key] = torch.from_numpy(present[azimuth]).permute(2, 0, 1).contiguous()
            frames.append(images[key])
        order.append(torch.stack(frames))
    unique_keys = list(images)
    stacked = torch.stack([images[key] for key in unique_keys])
    triplet = torch.stack(order)
    return {"unique": stacked, "keys": unique_keys, "triplet": triplet}


def encode(model: SmoothIE, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        return model.encode_cls(normalize_uint8(images, device)).float()


def geometry(features: torch.Tensor) -> dict[str, torch.Tensor]:
    """features: (N, 3, D) raw CLS for a 5° triplet."""
    unit = F.normalize(features, dim=-1)
    step_a = unit[:, 1] - unit[:, 0]
    step_b = unit[:, 2] - unit[:, 1]
    norm_a = step_a.norm(dim=-1)
    norm_b = step_b.norm(dim=-1)
    cosine = (step_a * step_b).sum(dim=-1) / norm_a.clamp_min(1e-6) / norm_b.clamp_min(1e-6)
    cosine = cosine.clamp(-1.0 + 1e-4, 1.0 - 1e-4)
    distance = 0.5 * (
        (1.0 - (unit[:, 0] * unit[:, 1]).sum(dim=-1)) + (1.0 - (unit[:, 1] * unit[:, 2]).sum(dim=-1))
    )
    return {
        "turning": torch.acos(cosine).mean(),
        "distance": distance.mean(),
        "step_norm": torch.cat([norm_a, norm_b]).mean(),
        "preservation": torch.zeros((), device=features.device),
    }


def flat_grad(loss: torch.Tensor, parameters: list[torch.nn.Parameter]) -> torch.Tensor:
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return torch.cat(
        [torch.zeros_like(parameter).reshape(-1) if grad is None else grad.reshape(-1) for parameter, grad in zip(parameters, grads)]
    )


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.dot(left, right) / left.norm().clamp_min(1e-12) / right.norm().clamp_min(1e-12))


def apply_step(parameters: list[torch.nn.Parameter], direction: torch.Tensor, scale: float) -> list[torch.Tensor]:
    saved = [parameter.detach().clone() for parameter in parameters]
    offset = 0
    with torch.no_grad():
        for parameter in parameters:
            count = parameter.numel()
            parameter.add_(direction[offset : offset + count].view_as(parameter), alpha=scale)
            offset += count
    return saved


def restore(parameters: list[torch.nn.Parameter], saved: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for parameter, value in zip(parameters, saved):
            parameter.copy_(value)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    protocol, _spin_ids = subset_protocol()
    composition = triplet_composition(protocol)
    batch = load_batch(protocol)
    model = SmoothIE().to(device)
    model.train()
    parameters = [parameter for block in model.backbone.blocks[10:] for parameter in block.parameters()]
    parameters.extend(model.backbone.norm.parameters())
    triplet = batch["triplet"].to(device)
    flat_images = triplet.reshape(-1, *triplet.shape[2:])
    encoded = encode(model, flat_images, device).view(triplet.shape[0], 3, -1)
    teacher = encoded.detach()
    unit = F.normalize(encoded, dim=-1)
    teacher_unit = F.normalize(teacher, dim=-1)
    values = geometry(encoded)
    values["preservation"] = (1.0 - (unit * teacher_unit).sum(dim=-1)).mean()
    targets = {
        "turning": values["turning"],
        "distance": values["distance"],
        "step_norm": values["step_norm"],
        "preservation": values["preservation"],
        "laplacian": (unit[:, 2] - 2 * unit[:, 1] + unit[:, 0]).norm(dim=-1).mean(),
    }
    grads = {name: flat_grad(value, parameters) for name, value in targets.items()}
    alignments = {
        name: {other: cosine(grad, grads[other]) for other in grads}
        for name, grad in grads.items()
    }
    sgd_lr = 1e-5
    predicted = {}
    for loss_name, loss_grad in grads.items():
        predicted[loss_name] = {
            metric: float(-sgd_lr * torch.dot(loss_grad, grads[metric]))
            for metric in ("turning", "distance", "step_norm", "preservation", "laplacian")
        }
    probe_scale = 1e-3
    finite = {}
    base = {name: float(value.detach()) for name, value in targets.items()}
    for loss_name in ("turning", "distance", "laplacian"):
        direction = -grads[loss_name]
        direction = direction / direction.norm().clamp_min(1e-12)
        saved = apply_step(parameters, direction, probe_scale)
        with torch.no_grad():
            probed = encode(model, flat_images, device).view(triplet.shape[0], 3, -1)
            probed_values = geometry(probed)
            probed_unit = F.normalize(probed, dim=-1)
            drift = float((1.0 - (probed_unit * teacher_unit).sum(dim=-1)).mean())
            probed_step = float(probed_values["step_norm"])
            probed_turn = float(probed_values["turning"])
            probed_distance = float(probed_values["distance"])
        restore(parameters, saved)
        sgd_displacement = sgd_lr * float(grads[loss_name].norm())
        rescale = sgd_displacement / probe_scale
        finite[loss_name] = {
            "parameter_l2": probe_scale,
            "turning": probed_turn - base["turning"],
            "distance": probed_distance - base["distance"],
            "step_norm": probed_step - base["step_norm"],
            "preservation": drift - base["preservation"],
            "per_training_step": {
                "turning": (probed_turn - base["turning"]) * rescale,
                "distance": (probed_distance - base["distance"]) * rescale,
                "step_norm": (probed_step - base["step_norm"]) * rescale,
                "preservation": (drift - base["preservation"]) * rescale,
            },
        }
    report = {
        "probe_triplets": PROBE_TRIPLETS,
        "composition": composition,
        "at_frozen": base,
        "grad_l2": {name: float(grad.norm()) for name, grad in grads.items()},
        "alignment": alignments,
        "predicted_change_at_lr_1e-5": predicted,
        "finite_difference": finite,
    }
    (OUT / "objective_geometry.json").write_text(json.dumps(_plain(report), indent=2) + "\n")
    print(json.dumps(_plain({
        "composition": composition,
        "at_frozen": base,
        "grad_l2": report["grad_l2"],
        "turning_alignment": alignments["turning"],
        "finite_turning": finite["turning"]["per_training_step"],
        "finite_distance": finite["distance"]["per_training_step"],
    }), indent=2), flush=True)


if __name__ == "__main__":
    main()
