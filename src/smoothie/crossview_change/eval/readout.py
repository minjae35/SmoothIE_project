"""Linear readouts used by the pilot. No extra encoder."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def project_readouts(cls_tokens: np.ndarray, patch_means: np.ndarray, weight: np.ndarray) -> dict[str, np.ndarray]:
    """Center-image CLS and patch-mean, after the shared map. weight is [768, 768]."""
    mapped_cls = normalize_rows(np.asarray(cls_tokens, dtype=np.float32) @ weight.T)
    mapped_patch = normalize_rows(np.asarray(patch_means, dtype=np.float32) @ weight.T)
    concat = np.concatenate([mapped_cls, mapped_patch], axis=-1) / np.sqrt(2.0)
    return {"concat": concat.astype(np.float32), "cls": mapped_cls, "patch": mapped_patch}


def mean_variance(values: np.ndarray) -> float:
    return float(np.asarray(values, dtype=np.float64).var(axis=0).mean())


def effective_rank(values: np.ndarray) -> float:
    centered = np.asarray(values, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = singular ** 2
    total = float(energy.sum())
    if total <= 0:
        return 0.0
    probability = energy[energy > 0] / total
    return float(np.exp(-np.sum(probability * np.log(probability))))


def fit_logistic(features: np.ndarray, labels: np.ndarray, n_classes: int, lam: float = 0.01, device: str = "cpu") -> dict:
    """mean cross-entropy + lam * ||W||^2 / 2. Bias is not penalized."""
    torch.manual_seed(0)
    inputs = torch.as_tensor(features, dtype=torch.float64, device=device)
    target = torch.as_tensor(labels, dtype=torch.long, device=device)
    weight = torch.zeros(n_classes, features.shape[1], dtype=torch.float64, device=device, requires_grad=True)
    bias = torch.zeros(n_classes, dtype=torch.float64, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        lr=1.0,
        max_iter=1000,
        tolerance_grad=1e-6,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(inputs @ weight.T + bias, target) + 0.5 * lam * weight.square().sum()
        loss.backward()
        return loss

    final = optimizer.step(closure)
    gradient = float(torch.cat([weight.grad.reshape(-1), bias.grad.reshape(-1)]).norm())
    return {
        "weight": weight.detach().cpu().numpy(),
        "bias": bias.detach().cpu().numpy(),
        "loss": float(final.detach().cpu()),
        "grad_norm": gradient,
        "converged": gradient < 1e-5,
    }


def predict_logistic(features: np.ndarray, model: dict) -> np.ndarray:
    logits = np.asarray(features, dtype=np.float64) @ model["weight"].T + model["bias"]
    return np.argmax(logits, axis=1)


def fit_adam_linear(
    features: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 0.003,
    weight_decay: float = 1e-4,
    seed: int = 123,
    device: str = "cuda:0",
) -> dict:
    """Pilot video probe. Weight decay does not touch the bias."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    inputs = torch.as_tensor(features, dtype=torch.float32)
    target = torch.as_tensor(labels, dtype=torch.long)
    weight = torch.nn.Parameter(torch.zeros(n_classes, features.shape[1]))
    bias = torch.nn.Parameter(torch.zeros(n_classes))
    torch.nn.init.normal_(weight, std=0.01, generator=torch.Generator().manual_seed(seed))
    weight = torch.nn.Parameter(weight.detach().to(device))
    bias = torch.nn.Parameter(bias.detach().to(device))
    optimizer = torch.optim.AdamW(
        [{"params": [weight], "weight_decay": weight_decay}, {"params": [bias], "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.999),
    )
    count = inputs.shape[0]
    for _ in range(epochs):
        order = torch.randperm(count, generator=generator)
        for start in range(0, count, batch_size):
            chosen = order[start : start + batch_size]
            batch = inputs[chosen].to(device, non_blocking=True)
            batch_labels = target[chosen].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(batch @ weight.T + bias, batch_labels)
            loss.backward()
            optimizer.step()
    held = inputs.to(device)
    # weight is (class, feature). The training logits use weight.T; this prediction must too.
    prediction = torch.argmax(held @ weight.detach().T + bias.detach(), dim=1).cpu().numpy()
    return {"prediction_train": prediction, "weight": weight.detach().cpu(), "bias": bias.detach().cpu()}


def predict_linear(features: np.ndarray, model: dict, device: str = "cpu") -> np.ndarray:
    weight = model["weight"].to(device)
    bias = model["bias"].to(device)
    inputs = torch.as_tensor(features, dtype=torch.float32, device=device)
    return torch.argmax(inputs @ weight.T + bias, dim=1).cpu().numpy()
