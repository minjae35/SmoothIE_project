"""Compare frame-level and object-level InfoNCE negatives. Does not train."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/object_negative'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
LR = 1e-5
WD = 1e-4
TAU = 0.1


def load_train():
    spec = importlib.util.spec_from_file_location(
        'temporal_train_object_negative', ROOT / 'scripts/analysis/temporal_toybox/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flat_grad(value, params):
    grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    return torch.cat([
        torch.zeros(param.numel(), device=param.device) if grad is None else grad.reshape(-1)
        for grad, param in zip(grads, params)
    ])


def bundle(student, frozen):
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
    scale = 0.5 / groups
    positive = scale * (
        ((row.diag() - 1).detach() * logits.diag()).sum()
        + ((col.diag() - 1).detach() * logits.diag()).sum()
    )
    off = 1 - eye
    negative = scale * ((row.detach() * logits * off).sum() + (col.detach() * logits * off).sum())
    representative = F.normalize(z[:, 0] + z[:, 2], dim=-1)
    hybrid = (z[:, 0] @ representative.T) / TAU
    hybrid = hybrid * off + torch.diag((z[:, 0] * z[:, 2]).sum(-1) / TAU)
    back = (z[:, 2] @ representative.T) / TAU
    back = back * off + torch.diag((z[:, 2] * z[:, 0]).sum(-1) / TAU)
    object_negative = scale * (
        (torch.softmax(hybrid, dim=-1).detach() * hybrid * off).sum()
        + (torch.softmax(back, dim=-1).detach() * back * off).sum()
    )
    adjacent = (1 - (z[:, 0] * z[:, 1]).sum(-1)).mean()
    far = (z[:, 0] * z[:, 2]).sum(-1).mean()
    sim = z[:, 0] @ z[:, 2].T
    discrimination = 0.5 * (
        (sim.diag() - (sim.sum(1) - sim.diag()) / (groups - 1)).mean()
        + (sim.diag() - (sim.sum(0) - sim.diag()) / (groups - 1)).mean()
    )
    return positive, negative, object_negative, anchor, rank, adjacent, far, discrimination


def unit_effect(grad, metric):
    norm = float(grad.norm())
    if norm < 1e-12:
        return 0.0, norm
    return float(torch.dot(metric, -grad / norm)), norm


def adam_delta(grad, params):
    pieces = []
    cursor = 0
    for param in params:
        count = param.numel()
        g = grad[cursor:cursor + count]
        adaptive = g / (g.abs() + 1e-8)
        decay = (WD * param.detach().reshape(-1))
        pieces.append(-LR * (adaptive + decay))
        cursor += count
    return torch.cat(pieces)


def interval(samples):
    values = np.asarray(samples, dtype=np.float64)
    draw = values[np.random.default_rng(0).integers(0, len(values), size=(10000, len(values)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(mean=float(values.mean()), ci95=[float(low), float(high)])


def one(model, train, clips, indexes):
    params = [p for p in model.parameters() if p.requires_grad]
    student, frozen = train.forward(model, train.batch(clips, indexes))
    positive, old, new, anchor, rank, adjacent, far, discrimination = bundle(student, frozen)
    grads = {
        'positive': flat_grad(positive, params),
        'negative_old': flat_grad(old, params),
        'negative_new': flat_grad(new, params),
        'anchor': flat_grad(anchor, params),
    }
    split = grads['positive'] + grads['negative_old']
    rank_grad = flat_grad(rank, params)
    metrics = {
        'adjacent': flat_grad(adjacent, params),
        'far': flat_grad(far, params),
        'discrimination': flat_grad(discrimination, params),
    }
    effects = {}
    for name, grad in grads.items():
        cell = {}
        for metric, direction in metrics.items():
            value, norm = unit_effect(grad, direction)
            delta = adam_delta(grad, params)
            cell[metric] = dict(unit_descent=value, adam_step=float(torch.dot(direction, delta)))
            cell['grad_norm'] = norm
        effects[name] = cell
    old_g, new_g = grads['negative_old'], grads['negative_new']
    cosine = float(F.cosine_similarity(old_g, new_g, dim=0)) if float(old_g.norm()) > 0 and float(new_g.norm()) > 0 else None
    return dict(
        effects=effects,
        negative_cosine=cosine,
        split_cosine=float(F.cosine_similarity(split, rank_grad, dim=0)),
        levels=dict(adjacent=float(adjacent.detach()), far=float(far.detach()),
                    discrimination=float(discrimination.detach())),
    )


def summarize(rows):
    out = dict(
        levels={name: float(np.mean([row['levels'][name] for row in rows]))
                for name in ('adjacent', 'far', 'discrimination')},
        split_cosine_min=min(row['split_cosine'] for row in rows),
        negative_cosine_median=float(np.median([row['negative_cosine'] for row in rows])),
    )
    for name in ('negative_old', 'negative_new', 'positive', 'anchor'):
        cell = dict(grad_norm_median=float(np.median([row['effects'][name]['grad_norm'] for row in rows])))
        for metric in ('adjacent', 'far', 'discrimination'):
            cell[metric] = interval([row['effects'][name][metric]['unit_descent'] for row in rows])
            cell[metric]['adam_step_mean'] = float(np.mean([row['effects'][name][metric]['adam_step'] for row in rows]))
        out[name] = cell
    paired = {}
    for metric in ('adjacent', 'far', 'discrimination'):
        paired[metric] = interval([
            row['effects']['negative_new'][metric]['unit_descent'] - row['effects']['negative_old'][metric]['unit_descent']
            for row in rows
        ])
    out['new_minus_old'] = paired
    return out


def gate(summary, rule):
    old_adj = summary['negative_old']['adjacent']['mean']
    less = summary['new_minus_old']['adjacent']
    margin = summary['negative_new']['discrimination']
    margin_gap = summary['new_minus_old']['discrimination']
    far = summary['negative_new']['far']
    reasons = {
        'less_adjacent_damage': less['ci95'][1] < 0 and less['mean'] <= -0.2 * abs(old_adj),
        'margin_remains': margin['ci95'][0] > 0 and margin_gap['ci95'][0] > -0.02,
        'not_frame_alignment': far['ci95'][0] <= 0,
        'direction_changed': summary['negative_cosine_median'] <= 0.98,
    }
    return dict(reasons=reasons, pilot=all(reasons.values()), rule=rule)


def main():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    expected = (OUT / 'protocol.sha256').read_text().strip()
    if digest != expected:
        raise SystemExit('protocol changed after the lock')
    protocol = json.loads(blob)
    train = load_train()
    state = torch.load(PRIOR / 'control/checkpoint.pt', map_location='cpu', weights_only=False)
    rows = json.loads(train.META.read_text())['clips']
    clips = train.Clips(rows)
    order = train.group_order(rows)
    used = {tuple(int(v) for v in row) for row in order[:4000]}
    probe = [row for row in order[4000:] if tuple(int(v) for v in row) not in used][:32]
    if len(probe) != 32:
        raise SystemExit('probe batches are not separated')
    report = {}
    model, _ = train.fresh()
    for label, weights in (('frozen_init', None), ('control', state['model'])):
        if weights is None:
            model, _ = train.fresh()
        else:
            model.load_lora_state(weights)
        summary = summarize([one(model, train, clips, indexes) for indexes in probe])
        report[label] = summary
    decision = gate(report['frozen_init'], protocol['pilot_gate'])
    report['decision'] = decision
    (OUT / 'probe.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(decision=decision, frozen=report['frozen_init'], control=report['control']), indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
