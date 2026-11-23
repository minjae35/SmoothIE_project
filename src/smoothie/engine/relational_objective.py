"""Relational target between a view and one neighbor.

The bank is frozen CLS. Teacher and student use one mask and one temperature.
q keeps 0.75 of the current view and mixes in 0.25 of the neighbor.
"""

from __future__ import annotations

import math

import torch
from torch import nn

TAU = 0.1
MIX = 0.25
STEPS = 1000
WARMUP = 50
LR_BASE = 1e-3
LR_FLOOR = 1e-4


def learning_rate(
    step: int,
    total: int = STEPS,
    warmup: int = WARMUP,
    base: float = LR_BASE,
    floor: float = LR_FLOOR,
) -> float:
    """Linear warm-up, then cosine from the base rate down to the floor."""
    if step < 0 or step >= total:
        raise ValueError(f"step {step} is outside 0..{total - 1}")
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup - 1, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (base - floor) * cosine


def masked_log_softmax(logits: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    if keep.dtype != torch.bool:
        raise TypeError("the bank mask must be boolean")
    if logits.shape != keep.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and mask {tuple(keep.shape)} differ")
    masked = logits.masked_fill(~keep, torch.finfo(logits.dtype).min)
    return torch.log_softmax(masked, dim=-1)


def relation_log_probs(features: torch.Tensor, bank: torch.Tensor, keep: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    if tau <= 0:
        raise ValueError("temperature must be positive")
    return masked_log_softmax(features @ bank.T / tau, keep)


def mixed_targets(log_p: torch.Tensor, log_n: torch.Tensor, mix: float = MIX) -> tuple[torch.Tensor, torch.Tensor]:
    """Return probabilities q_i and q_j. Both inputs are log-probabilities."""
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be inside [0, 1]")
    current = log_p.exp()
    neighbor = log_n.exp()
    query = (1.0 - mix) * current + mix * neighbor
    partner = (1.0 - mix) * neighbor + mix * current
    return query, partner


def kl_from_log(target: torch.Tensor, log_student: torch.Tensor) -> torch.Tensor:
    """KL(target || student) per row. ``target`` is a probability."""
    safe = target.clamp_min(1e-12)
    return (target * (safe.log() - log_student)).sum(dim=-1)


def relational_loss(
    student_i: torch.Tensor,
    student_j: torch.Tensor,
    frozen_i: torch.Tensor,
    frozen_j: torch.Tensor,
    bank: torch.Tensor,
    keep: torch.Tensor,
    tau: float = TAU,
    mix: float = MIX,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Same mask for both views. The bank does not receive gradients."""
    if keep.shape[0] != student_i.shape[0] or keep.shape[0] != student_j.shape[0]:
        raise ValueError("the mask must have one row per pair")
    with torch.no_grad():
        log_i = relation_log_probs(frozen_i, bank, keep, tau)
        log_j = relation_log_probs(frozen_j, bank, keep, tau)
        target_i, target_j = mixed_targets(log_i, log_j, mix)
    log_s_i = relation_log_probs(student_i, bank, keep, tau)
    log_s_j = relation_log_probs(student_j, bank, keep, tau)
    temporal = 0.5 * (kl_from_log(target_i, log_s_i) + kl_from_log(target_j, log_s_j)).mean()
    preserve = 0.5 * (
        (1.0 - (student_i * frozen_i).sum(dim=-1)) + (1.0 - (student_j * frozen_j).sum(dim=-1))
    ).mean()
    terms = {"temporal": temporal, "preserve": preserve}
    return temporal + preserve, terms


def bank_keep(sample_groups: torch.Tensor, bank_groups: torch.Tensor) -> torch.Tensor:
    """True where the bank row belongs to a different linked group."""
    if sample_groups.ndim != 1 or bank_groups.ndim != 1:
        raise ValueError("group ids must be rank-1")
    return bank_groups.unsqueeze(0) != sample_groups.unsqueeze(1)


def parameter_grad_norm(module: nn.Module) -> float:
    total = torch.zeros((), device=next(module.parameters()).device)
    for parameter in module.parameters():
        if parameter.grad is not None:
            total = total + parameter.grad.detach().float().pow(2).sum()
    return float(torch.sqrt(total))
