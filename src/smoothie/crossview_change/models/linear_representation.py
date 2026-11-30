"""One shared bias-free linear map, initialized at identity."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def representation(cls_tokens: torch.Tensor, patch_means: torch.Tensor, weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """cls/patch are [N, 768]. weight is [768, 768] and multiplies on the right via W.T."""
    cls_out = F.normalize(cls_tokens @ weight.T, dim=-1, eps=eps)
    patch_out = F.normalize(patch_means @ weight.T, dim=-1, eps=eps)
    return torch.cat([cls_out, patch_out], dim=-1) / math.sqrt(2.0)


def identity_weight(dim: int = 768, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.eye(dim, device=device, dtype=dtype))


def teacher_vector(cls_shifts: torch.Tensor, patch_shifts: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """cls_shifts/patch_shifts: [N, 5, 768] already L2-normalized per shift."""
    cls_mean = F.normalize(cls_shifts.mean(dim=1), dim=-1, eps=eps)
    patch_mean = F.normalize(patch_shifts.mean(dim=1), dim=-1, eps=eps)
    return torch.cat([cls_mean, patch_mean], dim=-1) / math.sqrt(2.0)


def center_vector(cls_shift0: torch.Tensor, patch_shift0: torch.Tensor) -> torch.Tensor:
    return torch.cat([cls_shift0, patch_shift0], dim=-1) / math.sqrt(2.0)
