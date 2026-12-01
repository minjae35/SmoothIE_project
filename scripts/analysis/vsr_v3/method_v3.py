"""Validated v3 contrastive routing and per-window geometry."""

import torch
import torch.nn.functional as F
from smoothie.metrics.trajectory import STEP_FLOOR


def dense(z, mode):
    local = z[:, :5].transpose(0, 1)
    ref = z[:, 5]
    raw = (local @ ref.T) / 0.1
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    if mode == "plain":
        score = raw
    else:
        if mode == "vsr":
            mu = local.mean(0, keepdim=True)
            routed = mu + (local - mu).detach()
        elif mode == "magnitude":
            with torch.no_grad():
                w = (raw.softmax(1) + raw.softmax(2)).masked_fill(eye, 0) / (
                    10 * len(z)
                )
                g = (w @ ref) / 0.1
                ratio = (
                    g.mean(0, keepdim=True).expand_as(g).norm()
                    / g.norm().clamp_min(1e-12)
                ).clamp(0, 1)
            routed = local.detach() + ratio * (local - local.detach())
        else:
            raise ValueError(mode)
        score = torch.where(eye, raw, (routed @ ref.T) / 0.1)
    ids = torch.arange(len(z), device=z.device).repeat(5)
    return (
        F.cross_entropy(score.reshape(-1, len(z)), ids)
        + F.cross_entropy(score.transpose(1, 2).reshape(-1, len(z)), ids)
    ) * 0.5


def angles(a, b):
    return (
        (
            F.normalize(a, dim=-1, eps=STEP_FLOOR)
            * F.normalize(b, dim=-1, eps=STEP_FLOOR)
        )
        .sum(-1)
        .clamp(-1 + 1e-6, 1 - 1e-6)
        .acos()
    )


def metrics(z, f):
    edges = z[:, 1:5] - z[:, :4]
    fe = f[:, 1:5] - f[:, :4]
    a = f[:, 2] - f[:, 0]
    b = f[:, 4] - f[:, 2]
    d = (1 - (z[:, 1:5] * z[:, :4]).sum(-1)).mean(1)
    e = (angles(edges[:, 1], edges[:, 2]) - 0.5 * angles(a, b)).relu()
    j = edges.norm(dim=-1).clamp_min(STEP_FLOOR).log().diff(n=2, dim=1).abs().mean(1)
    eok = (
        (fe[:, 1:3].norm(dim=-1) >= STEP_FLOOR).all(1)
        & (a.norm(dim=-1) >= STEP_FLOOR)
        & (b.norm(dim=-1) >= STEP_FLOOR)
    )
    jok = (fe.norm(dim=-1) >= STEP_FLOOR).all(1)
    return torch.stack([d, e, j], 1), torch.stack([torch.ones_like(eok), eok, jok], 1)


def flags(f, s):
    m, valid = metrics(f, f)
    valid[:, 0] &= s == 1
    return m, valid


def objective(z, f, sc, b):
    m, _ = metrics(z, f)
    m0, v = flags(f, sc)
    residual = (m - m0 * z.new_tensor([0.95, 0.90, 0.90])).relu()
    denom = b[(sc == 3).long()]
    phi = ((residual / denom).square() * v).sum(0) / v.sum(0).clamp_min(1)
    return phi, (v & (residual > 0)).sum(0), v.sum(0)
