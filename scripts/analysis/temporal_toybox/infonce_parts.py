"""Decompose the trained Toybox InfoNCE on batches the 4000 updates did not use.

No new loss, no training step is kept, and the 73 held-out objects are not read.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/infonce_parts'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
LR = 1e-5
WD = 1e-4
TAU = 0.1


def load_train():
    spec = importlib.util.spec_from_file_location(
        'temporal_train_parts', ROOT / 'scripts/analysis/temporal_toybox/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flat_grad(value, params):
    grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    pieces = []
    for grad, param in zip(grads, params):
        pieces.append(torch.zeros(param.numel(), device=param.device) if grad is None else grad.reshape(-1))
    return torch.cat(pieces)


def parts(student, frozen):
    groups = student.shape[0] // 3
    student = student.reshape(groups, 3, student.shape[1], student.shape[2])
    frozen = frozen.reshape(groups, 3, frozen.shape[1], frozen.shape[2])
    valid = torch.ones(groups, 3, 24, 24, device=student.device)
    from surface import pooled
    z = torch.stack([pooled(student[:, index], valid[:, index]) for index in range(3)], 1)
    cosine = (F.normalize(student, dim=-1) * F.normalize(frozen, dim=-1)).sum(-1)
    anchor = 0.2 * (1 - cosine - 0.2).relu().mean()
    logits = z[:, 0] @ z[:, 2].T / TAU
    labels = torch.arange(groups, device=student.device)
    rank = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    eye = torch.eye(groups, device=student.device)
    row = torch.softmax(logits, dim=-1)
    col = torch.softmax(logits, dim=0)
    # cross_entropy averages over the group, then the two directions are averaged.
    scale = 0.5 / groups
    positive = scale * (
        ((row.diag() - 1).detach() * logits.diag()).sum()
        + ((col.diag() - 1).detach() * logits.diag()).sum()
    )
    off = 1 - eye
    negative = scale * ((row.detach() * logits * off).sum() + (col.detach() * logits * off).sum())
    adjacent = (1 - (z[:, 0] * z[:, 1]).sum(-1)).mean()
    far = (z[:, 0] * z[:, 2]).sum(-1).mean()
    sim = z[:, 0] @ z[:, 2].T
    margin = 0.5 * (
        (sim.diag() - (sim.sum(1) - sim.diag()) / (groups - 1)).mean()
        + (sim.diag() - (sim.sum(0) - sim.diag()) / (groups - 1)).mean()
    )
    return dict(
        positive=positive, negative=negative, anchor=anchor, rank=rank,
        adjacent=adjacent, far=far, discrimination=margin,
        positive_softmax=float(0.5 * (row.diag().detach().mean() + col.diag().detach().mean())),
        anchor_active=float((cosine < 0.8).detach().float().mean()),
        frozen_cosine=float(cosine.detach().mean()),
    )


def pack(params):
    return torch.cat([param.detach().reshape(-1) for param in params])


def adam_delta(grad, params):
    pieces = []
    cursor = 0
    adaptive_sq = 0.0
    decay_sq = 0.0
    for param in params:
        count = param.numel()
        g = grad[cursor:cursor + count].reshape_as(param)
        adaptive = g / (g.abs() + 1e-8)
        decay = WD * param.detach()
        pieces.append((-LR * (adaptive + decay)).reshape(-1))
        adaptive_sq += float((LR * adaptive).square().sum())
        decay_sq += float((LR * decay).square().sum())
        cursor += count
    return torch.cat(pieces), adaptive_sq ** 0.5, decay_sq ** 0.5


def effects(grads, metric_grads):
    out = {}
    for name, grad in grads.items():
        norm = float(grad.norm())
        unit = torch.zeros_like(grad) if norm < 1e-12 else -grad / norm
        gd = -LR * grad
        adam, adaptive_norm, decay_norm = adam_delta(grad, effects.params)
        cosine = float(F.cosine_similarity(gd, adam, dim=0)) if float(gd.norm()) > 0 and float(adam.norm()) > 0 else None
        cell = dict(grad_norm=norm, adam_adaptive_norm=adaptive_norm, adam_decay_norm=decay_norm,
                    adam_gd_cosine=cosine)
        for metric, gmetric in metric_grads.items():
            cell[metric] = dict(
                unit_descent=float(torch.dot(gmetric, unit)),
                gd_step=float(torch.dot(gmetric, gd)),
                adam_step=float(torch.dot(gmetric, adam)),
            )
        out[name] = cell
    return out


def one(model, train, clips, indexes):
    params = [p for p in model.parameters() if p.requires_grad]
    effects.params = params
    student, frozen = train.forward(model, train.batch(clips, indexes))
    values = parts(student, frozen)
    names = ('positive', 'negative', 'anchor')
    grads = {name: flat_grad(values[name], params) for name in names}
    full = flat_grad(values['rank'] + values['anchor'], params)
    rank_grad = flat_grad(values['rank'], params)
    split = grads['positive'] + grads['negative']
    residual = float((split + grads['anchor'] - full).norm() / full.norm().clamp_min(1e-12))
    split_cosine = float(F.cosine_similarity(split, rank_grad, dim=0))
    metrics = {name: flat_grad(values[name], params) for name in ('adjacent', 'far', 'discrimination')}
    signal = {name: grads[name] for name in names}
    signal['control'] = full
    return dict(
        residual=residual,
        split_cosine=split_cosine,
        positive_softmax=values['positive_softmax'],
        anchor_active=values['anchor_active'],
        frozen_cosine=values['frozen_cosine'],
        levels=dict(adjacent=float(values['adjacent']), far=float(values['far']),
                    discrimination=float(values['discrimination'])),
        effects=effects(signal, metrics),
    )


def check_step(model, train, clips, indexes):
    params = [p for p in model.parameters() if p.requires_grad]
    saved = [param.detach().clone() for param in params]
    student, frozen = train.forward(model, train.batch(clips, indexes))
    values = parts(student, frozen)
    target = values['negative']
    grad = flat_grad(target, params)
    predicted = float(torch.dot(flat_grad(values['adjacent'], params), -LR * grad))
    cursor = 0
    with torch.no_grad():
        for param in params:
            count = param.numel()
            param.add_((-LR * grad[cursor:cursor + count]).reshape_as(param))
            cursor += count
    student, frozen = train.forward(model, train.batch(clips, indexes))
    observed = float(parts(student, frozen)['adjacent']) - float(values['adjacent'])
    with torch.no_grad():
        for param, old in zip(params, saved):
            param.copy_(old)
    return dict(predicted=predicted, observed=observed)


def summarize(rows):
    keys = ('positive', 'negative', 'anchor', 'control')
    metrics = ('adjacent', 'far', 'discrimination')
    summary = dict(
        batches=len(rows),
        decomposition_residual_max=max(row['residual'] for row in rows),
        split_cosine_min=min(row['split_cosine'] for row in rows),
        positive_softmax_mean=float(np.mean([row['positive_softmax'] for row in rows])),
        anchor_active_mean=float(np.mean([row['anchor_active'] for row in rows])),
        frozen_cosine_mean=float(np.mean([row['frozen_cosine'] for row in rows])),
        levels={name: float(np.mean([row['levels'][name] for row in rows])) for name in metrics},
    )
    for key in keys:
        cell = dict(grad_norm_median=float(np.median([row['effects'][key]['grad_norm'] for row in rows])))
        cosines = [row['effects'][key]['adam_gd_cosine'] for row in rows if row['effects'][key]['adam_gd_cosine'] is not None]
        cell['adam_gd_cosine_median'] = None if not cosines else float(np.median(cosines))
        cell['adam_decay_over_adaptive_median'] = float(np.median([
            row['effects'][key]['adam_decay_norm'] / max(row['effects'][key]['adam_adaptive_norm'], 1e-12)
            for row in rows]))
        for metric in metrics:
            samples = np.array([row['effects'][key][metric]['unit_descent'] for row in rows])
            draw = samples[np.random.default_rng(0).integers(0, len(samples), size=(10000, len(samples)))].mean(1)
            cell[metric] = dict(
                unit_descent_mean=float(samples.mean()),
                unit_descent_ci95=[float(x) for x in np.quantile(draw, [0.025, 0.975])],
                gd_step_mean=float(np.mean([row['effects'][key][metric]['gd_step'] for row in rows])),
                adam_step_mean=float(np.mean([row['effects'][key][metric]['adam_step'] for row in rows])),
                batches_increasing=int(sum(row['effects'][key][metric]['unit_descent'] > 0 for row in rows)),
            )
        summary[key] = cell
    return summary


def main():
    train = load_train()
    state = torch.load(PRIOR / 'control/checkpoint.pt', map_location='cpu', weights_only=False)
    if state['step'] != 4000 or 'optimizer' in state:
        raise SystemExit('control checkpoint is not the expected weight-only file')
    rows = json.loads(train.META.read_text())['clips']
    clips = train.Clips(rows)
    order = train.group_order(rows)
    used = {tuple(int(v) for v in row) for row in order[:4000]}
    probe = [row for row in order[4000:] if tuple(int(v) for v in row) not in used][:32]
    if len(probe) != 32:
        raise SystemExit(f'need 32 unused batches, found {len(probe)}')
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(
        probe_batches=32,
        probe_starts_after_update=4000,
        optimizer_state='absent',
        adamw='one cold step, moments start at zero, so this is not the step-4000 Adam direction',
    )
    model, _ = train.fresh()
    report['linear_check'] = check_step(model, train, clips, probe[0])
    collected = {}
    for label, loader in (
        ('frozen_init', None),
        ('control', state['model']),
    ):
        if loader is None:
            model, _ = train.fresh()
        else:
            model.load_lora_state(loader)
        batch_rows = [one(model, train, clips, indexes) for indexes in probe]
        collected[label] = summarize(batch_rows)
        worst = max(row['residual'] for row in batch_rows)
        least = min(row['split_cosine'] for row in batch_rows)
        if worst > 0.02 or least < 0.999:
            raise SystemExit(f'{label} decomposition residual {worst} cosine {least}')
    report['states'] = collected
    (OUT / 'probe.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
