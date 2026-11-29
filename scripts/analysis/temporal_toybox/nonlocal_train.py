"""Same Toybox run as seed 0, with the L2 term on (t, t+4) instead of (t, t+1)."""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
LAM = 0.5052485834408159
EXPECTED = '84bace4582130b7f6a5f281fd8af84d378b4403bcb8eb163008dbc01e7863fb0'


def load_train():
    spec = importlib.util.spec_from_file_location(
        'temporal_train', ROOT / 'scripts/analysis/temporal_toybox/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grad_norm(value, params):
    grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    pieces = [grad.detach().norm() for grad in grads if grad is not None]
    return torch.linalg.vector_norm(torch.stack(pieces)).item()


def main():
    train = load_train()
    rows = json.loads(train.META.read_text())['clips']
    clips = train.Clips(rows)
    order = train.group_order(rows)
    folder = OUT / 'nonlocal'
    folder.mkdir(parents=True, exist_ok=True)
    model, initial = train.fresh()
    if initial != EXPECTED:
        raise SystemExit(f'init {initial} does not match seed 0')
    params = [p for p in model.parameters() if p.requires_grad]
    adjacent, shifted, rank_norms = [], [], []
    for index in range(32):
        student, frozen = train.forward(model, train.batch(clips, order[index]))
        base, rank, smooth = train.losses(student, frozen)
        groups = student.shape[0] // 3
        z = student.reshape(groups, 3, student.shape[1], student.shape[2])
        valid = torch.ones(groups, 3, 24, 24, device=student.device)
        from surface import pooled
        pooled_z = torch.stack([pooled(z[:, i], valid[:, i]) for i in range(3)], 1)
        far = ((pooled_z[:, 0] - pooled_z[:, 2]) ** 2).sum(-1).mean()
        rank_norms.append(grad_norm(rank, params))
        adjacent.append(grad_norm(smooth, params))
        shifted.append(grad_norm(far, params))
        model.zero_grad(set_to_none=True)
    record = dict(
        lambda_smooth=LAM,
        batches=32,
        same_order=True,
        same_images=True,
        adjacent_pair=[0, 1],
        nonlocal_pair=[0, 2],
        grad_median_rank=float(np.median(rank_norms)),
        grad_median_adjacent=float(np.median(adjacent)),
        grad_median_nonlocal=float(np.median(shifted)),
        grad_ratio_nonlocal_over_adjacent=float(np.median(shifted) / np.median(adjacent)),
    )
    (folder / 'gradients.json').write_text(json.dumps(record, indent=1))
    print(json.dumps(record), flush=True)
    del model
    torch.cuda.empty_cache()
    model, digest = train.fresh()
    if digest != EXPECTED:
        raise SystemExit('reinit changed')
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)

    def losses(student, frozen):
        base, rank, adjacent_term = train.losses(student, frozen)
        groups = student.shape[0] // 3
        z = student.reshape(groups, 3, student.shape[1], student.shape[2])
        valid = torch.ones(groups, 3, 24, 24, device=student.device)
        from surface import pooled
        pooled_z = torch.stack([pooled(z[:, view], valid[:, view]) for view in range(3)], 1)
        far = ((pooled_z[:, 0] - pooled_z[:, 2]) ** 2).sum(-1).mean()
        return base, rank, far

    begin = time.time()
    log = (folder / 'log.jsonl').open('w')
    done = 0
    for step in range(1, 4001):
        opt.zero_grad(set_to_none=True)
        student, frozen = train.forward(model, train.batch(clips, order[step - 1]))
        base, rank, far = losses(student, frozen)
        (base + LAM * far).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        done = step
        if step % 50 == 0 or step == 4000:
            log.write(json.dumps(dict(step=step, elapsed=round(time.time() - begin, 2),
                                      rank=float(rank), smooth=float(far))) + '\n')
            log.flush()
    log.close()
    elapsed = time.time() - begin
    torch.save(dict(model=model.lora_state(), step=done, arm='nonlocal', seed=0,
                    initial=digest, lambda_smooth=LAM, pair=[0, 2]), folder / 'checkpoint.pt')
    (folder / 'finished.json').write_text(json.dumps(dict(step=done, elapsed_s=elapsed)))
    if done != 4000:
        raise SystemExit(f'stopped at {done}')
    print(json.dumps(dict(step=done, elapsed_s=elapsed)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
