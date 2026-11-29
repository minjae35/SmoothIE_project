"""Three sparse-view arms. Same images, updates, and pairs. Only the L2 target changes."""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/sparse_views'
CACHE = Path('/dev/shm/sparse_views_train.npy')
GRID = list(range(0, 72, 6))


def load_train():
    spec = importlib.util.spec_from_file_location(
        'temporal_train', ROOT / 'scripts/analysis/temporal_toybox/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ids_and_manifest():
    lock = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
    catalog = json.loads((ROOT / 'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    family = json.loads((ROOT / 'outputs/smoothie_analysis/spatial_readout/split_manifest.json').read_text())['spin_family']
    pose = {row['spin_id'] for row in lock['pose_rows']}
    pose_families = {family[spin] for spin in pose}
    grid = set(GRID)
    train = sorted(row['spin_id'] for row in catalog
                   if grid.issubset(row['passed']) and row['spin_id'] not in pose
                   and family.get(row['spin_id']) not in pose_families)
    manifest = dict(train=train, same_object=train[:128], new_object=sorted(pose),
                    pose_families=sorted(pose_families), grid=GRID)
    return train, manifest


def cache_images(train):
    import sys
    sys.path[:0] = [str(ROOT / 'scripts')]
    from pilot_whole_partial import frame_path
    if CACHE.exists() and CACHE.stat().st_size == len(train) * 12 * 336 * 336 * 3:
        return np.lib.format.open_memmap(CACHE, mode='r', dtype='u1', shape=(len(train), 12, 336, 336, 3))
    data = np.lib.format.open_memmap(CACHE, mode='w+', dtype='u1', shape=(len(train), 12, 336, 336, 3))
    for row, spin in enumerate(train):
        for slot, azimuth in enumerate(GRID):
            with Image.open(frame_path(spin, azimuth)) as im:
                data[row, slot] = np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR))
        if row % 100 == 0:
            data.flush()
            print(dict(cached=row), flush=True)
    data.flush()
    return data


def schedule(count, n_train):
    rng = np.random.default_rng(0)
    spins = np.empty((count, 4), dtype=np.int64)
    base = np.empty((count, 4), dtype=np.int64)
    for step in range(count):
        spins[step] = rng.choice(n_train, size=4, replace=False)
        base[step] = rng.integers(0, 12, size=4)
    return spins, base


def batch(images, spins, base):
    picks = []
    for row, origin in zip(spins, base):
        for slot in (int(origin), (int(origin) + 1) % 12, (int(origin) + 3) % 12):
            picks.append(images[int(row), slot])
    return torch.from_numpy(np.stack(picks)).cuda()


def terms(student, frozen, pooled):
    groups, tokens, dim = student.shape
    groups //= 3
    student = student.reshape(groups, 3, tokens, dim)
    frozen = frozen.reshape(groups, 3, tokens, dim)
    valid = torch.ones(groups, 3, 24, 24, device=student.device)
    z = torch.stack([pooled(student[:, view], valid[:, view]) for view in range(3)], 1)
    cosine = (F.normalize(student, dim=-1) * F.normalize(frozen, dim=-1)).sum(-1)
    anchor = (1 - cosine - 0.2).relu().mean()
    logits = z[:, 1] @ z[:, 2].T / 0.1
    labels = torch.arange(groups, device=student.device)
    rank = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    local = ((z[:, 0] - z[:, 1]) ** 2).sum(-1).mean()
    far = ((z[:, 0] - z[:, 2]) ** 2).sum(-1).mean()
    return rank + 0.2 * anchor, rank, local, far


def grad_norm(value, params):
    grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    pieces = [grad.detach().norm() for grad in grads if grad is not None]
    return torch.linalg.vector_norm(torch.stack(pieces)).item()


def main():
    train = load_train()
    from surface import pooled
    OUT.mkdir(parents=True, exist_ok=True)
    ids, manifest = ids_and_manifest()
    (OUT / 'manifest.json').write_text(json.dumps(manifest))
    begun = time.time()
    images = cache_images(ids)
    spins, base = schedule(4000, len(ids))
    np.save(OUT / 'spins.npy', spins)
    np.save(OUT / 'base.npy', base)
    model, initial = train.fresh()
    params = [p for p in model.parameters() if p.requires_grad]
    rank_g, local_g, far_g = [], [], []
    for step in range(32):
        student, frozen = train.forward(model, batch(images, spins[step], base[step]))
        base_loss, rank, local, far = terms(student, frozen, pooled)
        rank_g.append(grad_norm(rank, params))
        local_g.append(grad_norm(local, params))
        far_g.append(grad_norm(far, params))
        model.zero_grad(set_to_none=True)
    med = np.median(np.stack([rank_g, local_g, far_g]), axis=1)
    lam_local = float(0.1 * med[0] / med[1])
    lam_far = float(0.1 * med[0] / med[2])
    record = dict(initial=initial, grad_median_rank=float(med[0]), grad_median_local=float(med[1]),
                  grad_median_far=float(med[2]), lambda_local=lam_local, lambda_far=lam_far,
                  cache_s=round(time.time() - begun, 2), train_spins=len(ids))
    (OUT / 'gradients.json').write_text(json.dumps(record, indent=1))
    print(json.dumps(record), flush=True)
    del model
    torch.cuda.empty_cache()
    clock = time.time()
    for arm, coefficient, which in (('control', 0.0, None), ('local', lam_local, 'local'), ('far', lam_far, 'far')):
        model, digest = train.fresh()
        if digest != initial:
            raise SystemExit('init changed')
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
        folder = OUT / arm
        folder.mkdir(parents=True, exist_ok=True)
        arm_begin = time.time()
        with (folder / 'log.jsonl').open('w') as log:
            for step in range(1, 4001):
                if time.time() - clock > 15 * 60:
                    raise SystemExit(f'training exceeded 15 minutes at {arm} step {step}')
                opt.zero_grad(set_to_none=True)
                student, frozen = train.forward(model, batch(images, spins[step - 1], base[step - 1]))
                base_loss, rank, local, far = terms(student, frozen, pooled)
                extra = local if which == 'local' else far if which == 'far' else local * 0
                (base_loss + coefficient * extra).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                if step % 50 == 0 or step == 4000:
                    log.write(json.dumps(dict(step=step, elapsed=round(time.time() - arm_begin, 2),
                                              rank=float(rank.detach()), local=float(local.detach()),
                                              far=float(far.detach()))) + '\n')
                    log.flush()
        elapsed = time.time() - arm_begin
        torch.save(dict(model=model.lora_state(), step=4000, arm=arm, initial=digest,
                        lambda_local=lam_local, lambda_far=lam_far), folder / 'checkpoint.pt')
        (folder / 'finished.json').write_text(json.dumps(dict(step=4000, elapsed_s=elapsed)))
        print(dict(arm=arm, elapsed_s=round(elapsed, 2)), flush=True)
        del model, opt
        torch.cuda.empty_cache()
    print(dict(train_s=round(time.time() - clock, 2)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
