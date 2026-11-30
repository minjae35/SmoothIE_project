"""Six-view objectives applied to the final normalized patch-pooled representation."""

import torch
import torch.nn.functional as F
from smoothie.metrics.trajectory import STEP_FLOOR

RATIOS = (0.95, 0.90, 0.90)


def negative_gradient(z, temperature):
    a, b = z[:, 2], z[:, 5]
    logits = a @ b.T / temperature
    coeff = (logits.softmax(1) + logits.softmax(0)) / (2 * len(z))
    coeff = coeff.masked_fill(torch.eye(len(z), dtype=torch.bool, device=z.device), 0.0)
    gradient = torch.zeros_like(z)
    gradient[:, 2] = coeff @ b / temperature
    gradient[:, 5] = coeff.T @ a / temperature
    return gradient


def contrastive(z, mode, temperature=0.1, return_logits=False):
    if z.dtype in (torch.float16, torch.bfloat16):
        z = z.float()
    a, b = z[:, 2], z[:, 5]
    raw = a @ b.T / temperature
    if mode == "vsr":
        mean = z.mean(1, keepdim=True)
        routed = mean + (z - mean).detach()
        negative = routed[:, 2] @ routed[:, 5].T / temperature
    elif mode == "magnitude_control":
        with torch.no_grad():
            g = negative_gradient(z, temperature)
            scale = (g.mean(1, keepdim=True).expand_as(g).norm() / g.norm().clamp_min(1e-12)).clamp(
                0, 1
            )
        negative = raw.detach() + scale * (raw - raw.detach())
    elif mode in ("geometry_control", "matched_nonlocal"):
        negative = raw
    else:
        raise ValueError(mode)
    logits = torch.where(
        torch.eye(len(z), device=z.device, dtype=torch.bool),
        (a * b).sum(-1)[:, None] / temperature,
        negative,
    )
    ids = torch.arange(len(z), device=z.device)
    loss = 0.5 * (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids))
    return (loss, logits) if return_logits else loss


def geometry(z, reference):
    fine = z[:, 1:5] - z[:, :4]
    unit = F.normalize(fine, dim=-1, eps=STEP_FLOOR)
    angles = (unit[:, :-1] * unit[:, 1:]).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6).acos()
    coarse = reference[:, [2, 4]] - reference[:, [0, 2]]
    directions = F.normalize(coarse, dim=-1, eps=STEP_FLOOR)
    theta = (directions[:, 0] * directions[:, 1]).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6).acos()
    valid = ((reference[:, 1:5] - reference[:, :4]).norm(dim=-1) >= STEP_FLOOR).all(1)
    valid = valid & (coarse.norm(dim=-1) >= STEP_FLOOR).all(1)
    e = (angles - 0.5 * theta[:, None]).relu().mean(1)
    j = fine.norm(dim=-1).clamp_min(STEP_FLOOR).log().diff(n=2, dim=1).abs().mean(1)
    d = (1 - (z[:, 1:5] * z[:, :4]).sum(-1)).mean()
    count = valid.sum().clamp_min(1)
    return torch.stack([d, (e * valid).sum() / count, (j * valid).sum() / count]), valid


def terms(z, reference, anchor, arm, progress, b, a, nonlocal_feature=None, original_weight=None):
    c = contrastive(z, arm)
    if arm == "matched_nonlocal":
        if nonlocal_feature is None or original_weight is None:
            raise ValueError("original t±3 input and locked weight required")
        loss = (
            c
            + 0.2 * anchor
            + original_weight * (z[:, 2] - nonlocal_feature).square().sum(-1).mean()
        )
        return loss, dict(C=c, anchor=anchor)
    m, valid = geometry(z, reference)
    f, _ = geometry(reference, reference)
    target = 1 - min(progress, 1.0) * (1 - z.new_tensor(RATIOS))
    residual = m - target * f
    phi = (residual.relu() / b).square()
    weighted = 0.5 * a * phi
    return c + 0.2 * anchor + weighted.sum(), dict(
        C=c,
        anchor=anchor,
        metrics=m,
        frozen=f,
        residual=residual,
        phi=phi,
        weighted=weighted,
        valid=valid.float().mean(),
    )
