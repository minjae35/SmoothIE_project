"""Train the two missing cells of the gradient-matched 2x2. Does not touch reused checkpoints."""
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/matched'
STORED_ADJACENT = 0.04752212390303612
STORED_NONLOCAL = 0.08233239874243736
EXPECTED = '84bace4582130b7f6a5f281fd8af84d378b4403bcb8eb163008dbc01e7863fb0'


def load_train():
    spec = importlib.util.spec_from_file_location(
        'temporal_train_matched', ROOT / 'scripts/analysis/temporal_toybox/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def protocol():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    expected = (OUT / 'protocol.sha256').read_text().strip()
    if digest != expected:
        raise SystemExit('protocol changed after the lock')
    return json.loads(blob)


def grad_norm(value, params):
    grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    pieces = [grad.detach().norm() for grad in grads if grad is not None]
    if not pieces:
        raise RuntimeError('gradient was empty')
    return torch.linalg.vector_norm(torch.stack(pieces)).item()


def pair_l2(student, left, right):
    from surface import pooled
    groups = student.shape[0] // 3
    views = student.reshape(groups, 3, student.shape[1], student.shape[2])
    valid = torch.ones(groups, 3, 24, 24, device=student.device)
    pooled_views = torch.stack([pooled(views[:, index], valid[:, index]) for index in range(3)], 1)
    return ((pooled_views[:, left] - pooled_views[:, right]) ** 2).sum(-1).mean()


def measure(train, clips, order):
    model, initial = train.fresh()
    if initial != EXPECTED:
        raise SystemExit(f'init {initial} does not match seed 0')
    params = [p for p in model.parameters() if p.requires_grad]
    rank_norms, adjacent, shifted = [], [], []
    for index in range(32):
        student, _frozen = train.forward(model, train.batch(clips, order[index]))
        _base, rank, smooth = train.losses(student, _frozen)
        far = pair_l2(student, 0, 2)
        rank_norms.append(grad_norm(rank, params))
        adjacent.append(grad_norm(smooth, params))
        shifted.append(grad_norm(far, params))
        model.zero_grad(set_to_none=True)
    del model
    torch.cuda.empty_cache()
    return dict(
        batches=32,
        grad_median_rank=float(np.median(rank_norms)),
        grad_median_adjacent=float(np.median(adjacent)),
        grad_median_nonlocal=float(np.median(shifted)),
        grad_ratio_nonlocal_over_adjacent=float(np.median(shifted) / np.median(adjacent)),
    )


def train_arm(train, clips, order, name, pair, lam, probe_only=0):
    model, digest = train.fresh()
    if digest != EXPECTED:
        raise SystemExit('reinit changed')
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
    steps = probe_only or 4000
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    begin = time.time()
    log_path = folder / ('probe.jsonl' if probe_only else 'log.jsonl')
    with log_path.open('w') as log:
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            student, frozen = train.forward(model, train.batch(clips, order[step - 1]))
            base, rank, local = train.losses(student, frozen)
            far = pair_l2(student, 0, 2)
            active = local if pair == [0, 1] else far
            record = step == 1 or step % 50 == 0 or step == steps
            if record and not probe_only:
                entry = dict(
                    step=step,
                    elapsed=round(time.time() - begin, 2),
                    rank_loss=float(rank),
                    local_loss=float(local),
                    nonlocal_loss=float(far),
                    grad_rank=grad_norm(rank, params),
                    grad_local=grad_norm(local, params),
                    grad_nonlocal=grad_norm(far, params),
                )
                entry['grad_weighted'] = lam * (entry['grad_local'] if pair == [0, 1] else entry['grad_nonlocal'])
                entry['pair_is_infonce_positive'] = pair == [0, 2]
                log.write(json.dumps(entry) + '\n')
                log.flush()
            (base + lam * active).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    elapsed = time.time() - begin
    if probe_only:
        del model, opt
        torch.cuda.empty_cache()
        return elapsed
    torch.save(dict(model=model.lora_state(), step=steps, arm=name, seed=0, initial=digest,
                    lambda_smooth=lam, pair=pair), folder / 'checkpoint.pt')
    (folder / 'finished.json').write_text(json.dumps(dict(step=steps, elapsed_s=elapsed, arm=name, lambda_smooth=lam, pair=pair)))
    del model, opt
    torch.cuda.empty_cache()
    return elapsed


def main():
    spec = protocol()
    train = load_train()
    rows = json.loads(train.META.read_text())['clips']
    clips = train.Clips(rows)
    order = train.group_order(rows)
    fresh_grads = measure(train, clips, order)
    for key, stored in (('grad_median_adjacent', STORED_ADJACENT), ('grad_median_nonlocal', STORED_NONLOCAL)):
        if abs(fresh_grads[key] - stored) / stored > 0.10:
            (OUT / 'calibration.json').write_text(json.dumps(dict(fresh=fresh_grads, status='mismatch'), indent=1))
            raise SystemExit(f'{key} moved more than 10 percent: {fresh_grads[key]} vs {stored}')
    targets = spec['design']['targets']
    lam_local = targets['strong_effective'] / fresh_grads['grad_median_adjacent']
    lam_nonlocal = targets['weak_effective'] / fresh_grads['grad_median_nonlocal']
    calibration = dict(
        fresh=fresh_grads,
        lambda_strong_local=lam_local,
        lambda_weak_nonlocal=lam_nonlocal,
        effective_strong_local=lam_local * fresh_grads['grad_median_adjacent'],
        effective_weak_nonlocal=lam_nonlocal * fresh_grads['grad_median_nonlocal'],
        status='matched',
    )
    (OUT / 'calibration.json').write_text(json.dumps(calibration, indent=1))
    print(json.dumps(calibration), flush=True)
    probe_s = train_arm(train, clips, order, 'probe_local', [0, 1], lam_local, probe_only=8)
    projected = probe_s / 8 * 4000
    timing = dict(probe_steps=8, probe_s=probe_s, projected_one_arm_s=projected, projected_two_arms_s=projected * 2)
    (OUT / 'timing_probe.json').write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing), flush=True)
    if projected > 20 * 60:
        raise SystemExit('projected arm exceeds 20 minutes; not starting the 4000-step runs')
    for name, pair, lam in (('strong_local', [0, 1], lam_local), ('weak_nonlocal', [0, 2], lam_nonlocal)):
        elapsed = train_arm(train, clips, order, name, pair, lam)
        print(json.dumps(dict(arm=name, elapsed_s=elapsed)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
