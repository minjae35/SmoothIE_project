"""Cross-entropy on explicit batch, time, view, and region axes.

q and student logits are probabilities and raw logits respectively.
Region loss averages the 2TK cross-view pairs. Local loss averages the 2TL
same-frame pairs. Both means include the batch. Cross-time-target replaces
only the region target with the anchor frame. Local targets stay at time t.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def teacher_probability(logits: torch.Tensor, center: torch.Tensor, temperature: float) -> torch.Tensor:
    # logits (B, T, V, D)
    return torch.softmax((logits.float() - center.float()) / temperature, dim=-1)


def region_target(probability: torch.Tensor, arm: str) -> torch.Tensor:
    if arm != "cross_time_target":
        return probability
    return probability[:, :1].expand(-1, probability.shape[1], -1, -1)


def cross_entropy(target: torch.Tensor, logits: torch.Tensor, temperature: float) -> torch.Tensor:
    log_prob = F.log_softmax(logits.float() / temperature, dim=-1)
    return -(target * log_prob).sum(dim=-1)


def region_loss(target: torch.Tensor, student_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """target (B, T, V, D), student (B, T, V, K, D). Mean over u != v."""
    views = target.shape[2]
    terms = []
    for source in range(views):
        for destination in range(views):
            if source == destination:
                continue
            # (B, T, 1, D) against (B, T, K, D)
            terms.append(cross_entropy(target[:, :, source, None, :], student_logits[:, :, destination], temperature))
    return torch.stack(terms, dim=0).mean()


def local_loss(probability: torch.Tensor, student_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """probability (B, T, V, D), student (B, T, L, D). Each local crop is scored by both views."""
    terms = []
    for source in range(probability.shape[2]):
        terms.append(cross_entropy(probability[:, :, source, None, :], student_logits, temperature))
    return torch.stack(terms, dim=0).mean()


def total_loss(
    teacher_logits: torch.Tensor,
    region_logits: torch.Tensor,
    local_logits: torch.Tensor,
    center: torch.Tensor,
    arm: str,
    teacher_temperature: float = 0.07,
    student_temperature: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probability = teacher_probability(teacher_logits, center, teacher_temperature)
    region = region_loss(region_target(probability, arm), region_logits, student_temperature)
    local = local_loss(probability, local_logits, student_temperature)
    return 0.5 * region + 0.5 * local, region, local
