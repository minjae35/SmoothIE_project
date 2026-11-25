"""Information-preserving second-order regularization.

The direction term is zero when the fine turn is at most half the coarse turn,
so a smooth curve is allowed. It does not penalize the turning angle itself.
The speed term penalizes only the log ratio of the two central steps, not their
absolute length. Anchor and chord floors keep the representation from collapsing.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

FLOOR = 0.9
CEILING = 1.1


def _unit(features: torch.Tensor) -> torch.Tensor:
    return F.normalize(features.float(), dim=-1)


def _angle(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_norm = left.norm(dim=-1).clamp_min(1e-6)
    right_norm = right.norm(dim=-1).clamp_min(1e-6)
    cosine = (left * right).sum(dim=-1) / (left_norm * right_norm)
    return torch.acos(cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6))


def _chord(features: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return (features[:, end] - features[:, start]).norm(dim=-1)


def second_order_terms(
    student: torch.Tensor,
    reference: torch.Tensor,
    far_student: torch.Tensor | None = None,
    far_reference: torch.Tensor | None = None,
    far_valid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return the unweighted terms for a batch of five-frame windows.

    ``student`` and ``reference`` have shape ``[batch, 5, dim]``. The reference
    does not receive gradients. A far pair is two views separated by a long
    azimuth gap, with ``far_valid`` selecting the rows whose frames exist.
    """
    if student.ndim != 3 or student.shape[1] != 5 or reference.shape != student.shape:
        raise ValueError(f"expected matching [batch, 5, dim] windows, got {tuple(student.shape)} and {tuple(reference.shape)}")
    current = _unit(student)
    target = _unit(reference).detach()
    fine_left = current[:, 2] - current[:, 1]
    fine_right = current[:, 3] - current[:, 2]
    coarse_left = current[:, 2] - current[:, 0]
    coarse_right = current[:, 4] - current[:, 2]
    reference_coarse_left = target[:, 2] - target[:, 0]
    reference_coarse_right = target[:, 4] - target[:, 2]
    fine_angle = _angle(fine_left, fine_right)
    own_excess = torch.relu(fine_angle - _angle(coarse_left, coarse_right) / 2.0)
    paired_excess = torch.relu(fine_angle - _angle(reference_coarse_left, reference_coarse_right) / 2.0)
    direction = own_excess.square().mean() + paired_excess.square().mean()
    speed_ratio = fine_right.norm(dim=-1).clamp_min(1e-6).log() - fine_left.norm(dim=-1).clamp_min(1e-6).log()
    speed = speed_ratio.square().mean()
    keep = current.new_zeros(())
    for start, end in ((1, 2), (2, 3), (0, 4)):
        deficit = torch.relu(FLOOR * _chord(target, start, end) - _chord(current, start, end))
        keep = keep + deficit.square().mean()
    anchor = (1.0 - (current * target).sum(dim=-1)).mean()
    far = current.new_zeros(())
    if far_student is not None or far_reference is not None:
        if far_student is None or far_reference is None or far_student.shape != far_reference.shape or far_student.shape[1] != 2:
            raise ValueError("a far pair needs two matching views")
        far_current = _unit(far_student)
        far_target = _unit(far_reference).detach()
        distance = (far_current[:, 0] - far_current[:, 1]).norm(dim=-1)
        reference_distance = (far_target[:, 0] - far_target[:, 1]).norm(dim=-1)
        penalty = torch.relu(FLOOR * reference_distance - distance).square() + torch.relu(distance - CEILING * reference_distance).square()
        if far_valid is not None:
            mask = far_valid.to(device=penalty.device, dtype=penalty.dtype)
            far = (penalty * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            far = penalty.mean()
    return {
        "anchor": anchor,
        "direction": direction,
        "speed": speed,
        "keep": keep,
        "far": far,
        "fine_angle": fine_angle.detach(),
        "own_excess": own_excess.detach(),
        "paired_excess": paired_excess.detach(),
    }


def combine_terms(terms: dict[str, torch.Tensor], weights: dict[str, float]) -> torch.Tensor:
    total = terms["anchor"].new_zeros(())
    for name in ("anchor", "direction", "speed", "keep", "far"):
        total = total + float(weights.get(name, 0.0)) * terms[name]
    return total
