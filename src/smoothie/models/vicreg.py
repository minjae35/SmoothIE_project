"""Temporal VICReg, matching the official term average.

Invariance is the mean squared error. The two variance penalties are averaged.
The two covariance penalties are summed. Weights are 25/25/1. Statistics use
float32 and the actual gathered batch, with sample denominator N - 1.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    n, m = matrix.shape
    if n != m:
        raise ValueError("covariance must be square")
    return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class _Gather(torch.autograd.Function):
    """All-gather that keeps the full-batch VICReg gradient under DDP averaging."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor):
        gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, tensor.contiguous())
        return tuple(gathered)

    @staticmethod
    def backward(ctx, *grads):
        stacked = torch.stack(grads)
        dist.all_reduce(stacked)
        return stacked[dist.get_rank()]


def gather_embeddings(tensor: torch.Tensor) -> torch.Tensor:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    return torch.cat(_Gather.apply(tensor), dim=0)


def temporal_vicreg(z1: torch.Tensor, z2: torch.Tensor, sim_weight: float = 25.0, var_weight: float = 25.0, cov_weight: float = 1.0) -> dict[str, torch.Tensor]:
    if z1.ndim != 2 or z2.shape != z1.shape:
        raise ValueError(f"expected matching 2D batches, got {tuple(z1.shape)} and {tuple(z2.shape)}")
    if z1.shape[0] < 2:
        raise ValueError("variance and covariance need at least two samples")
    left = z1.float()
    right = z2.float()
    invariance = F.mse_loss(left, right)
    left = left - left.mean(dim=0)
    right = right - right.mean(dim=0)
    std_left = torch.sqrt(left.var(dim=0, unbiased=True) + 1e-4)
    std_right = torch.sqrt(right.var(dim=0, unbiased=True) + 1e-4)
    variance = torch.mean(F.relu(1.0 - std_left)) / 2 + torch.mean(F.relu(1.0 - std_right)) / 2
    count = left.shape[0]
    width = left.shape[1]
    cov_left = (left.T @ left) / (count - 1)
    cov_right = (right.T @ right) / (count - 1)
    covariance = _off_diagonal(cov_left).pow(2).sum().div(width) + _off_diagonal(cov_right).pow(2).sum().div(width)
    total = sim_weight * invariance + var_weight * variance + cov_weight * covariance
    return {
        "loss": total,
        "invariance": invariance.detach(),
        "variance": variance.detach(),
        "covariance": covariance.detach(),
    }
