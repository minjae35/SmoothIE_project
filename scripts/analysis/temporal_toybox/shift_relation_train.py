"""Shared versus independent spatial shifts on the existing temporal pairs.

The loss, data, initialization, optimizer and budget match the Toybox temporal
control. Only the dependence of the five-pixel shift across t, t+1 and t+4 changes.
"""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/shift_relation'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/temporal_toybox')]

_spec = importlib.util.spec_from_file_location(
    'temporal_train', ROOT / 'scripts/analysis/temporal_toybox/train.py')
_temporal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_temporal)
fresh, forward, group_order, losses, load_image = (
    _temporal.fresh, _temporal.forward, _temporal.group_order, _temporal.losses, _temporal.load_image)

SHIFTS = ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3))
STEPS = 4000


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    protocol = json.loads(blob)
    if protocol['steps'] != STEPS or protocol['loss'].startswith('Symmetric') is False:
        raise SystemExit('protocol does not match this trainer')
    if protocol['shifts'] != [list(item) for item in SHIFTS]:
        raise SystemExit('shift set drifted')
    return protocol


def shift_white(image, dx, dy):
    out = np.full_like(image, 255)
    height, width = image.shape[:2]
    out[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)] = image[
        max(0, -dy):min(height, height - dy), max(0, -dx):min(width, width - dx)]
    return out


def frames_of(row, index):
    frames = row['frames']
    start = index % (len(frames) - 4)
    return [frames[start], frames[start + 1], frames[start + 4]]


def batch(rows, indexes, shift_ids):
    images = []
    for slot, index in enumerate(indexes):
        index = int(index)
        for path, shift in zip(frames_of(rows[index], index), shift_ids[slot], strict=True):
            image = load_image(path)
            if image.shape != (336, 336, 3):
                raise SystemExit(f'{path} is {image.shape}, expected 336')
            dx, dy = SHIFTS[int(shift)]
            images.append(shift_white(image, dx, dy))
    return torch.from_numpy(np.stack(images)).cuda()


def schedule(rows):
    order = group_order(rows, count=STEPS)
    shared = np.random.default_rng(1).integers(0, len(SHIFTS), size=(STEPS, 4))
    independent = np.random.default_rng(2).integers(0, len(SHIFTS), size=(STEPS, 4, 3))
    if shared.min() < 0 or independent.min() < 0:
        raise SystemExit('shift draw left the locked set')
    if len(np.unique(shared)) != len(SHIFTS) or len(np.unique(independent)) != len(SHIFTS):
        raise SystemExit('a locked shift was never drawn')
    path = OUT / 'schedule.npz'
    if path.exists():
        old = np.load(path)
        if not (np.array_equal(old['order'], order) and np.array_equal(old['shared'], shared)
                and np.array_equal(old['independent'], independent)):
            raise SystemExit('schedule already exists and does not match the locked seeds')
    else:
        np.savez(path, order=order, shared=shared, independent=independent)
    return order, shared, independent


def run_arm(name, rows, order, shifts):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / 'checkpoint.pt'
    if destination.exists():
        raise SystemExit(f'{name} checkpoint already exists')
    model, digest = fresh()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
    begun = time.time()
    log = (folder / 'log.jsonl').open('w')
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        student, frozen = forward(model, batch(rows, order[step - 1], shifts[step - 1]))
        base, rank, smooth = losses(student, frozen)
        base.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step == STEPS:
            log.write(json.dumps(dict(step=step, elapsed=round(time.time() - begun, 2),
                                      rank=float(rank.detach()), smooth=float(smooth.detach()))) + '\n')
            log.flush()
            print(json.dumps(dict(arm=name, step=step, elapsed=round(time.time() - begun, 2))), flush=True)
    torch.save(dict(model=model.lora_state(), step=STEPS, arm=name, seed=0, initial=digest,
                    lambda_smooth=0.0), destination)
    (folder / 'finished.json').write_text(json.dumps(dict(
        step=STEPS, elapsed_s=round(time.time() - begun, 2), arm=name, initial=digest)))
    del model, opt
    torch.cuda.empty_cache()
    return digest


def main():
    protocol = locked()
    if (OUT / 'results.json').exists():
        raise SystemExit('results already written; refusing to train again')
    held = json.loads((ROOT / 'outputs/smoothie_analysis/temporal_toybox_heldout/protocol.json').read_text())
    banned = {(row['category'], str(row['id'])) for row in held['objects']}
    if len(banned) != 73:
        raise SystemExit('held-out list is not the locked 73')
    rows = json.loads((ROOT / 'outputs/smoothie_analysis/temporal_toybox/clips.json').read_text())['clips']
    trained = {(row['category'], str(row['object_id'])) for row in rows}
    if trained & banned:
        raise SystemExit('training clips overlap the 73 held-out objects')
    order, shared, independent = schedule(rows)
    _, initial = fresh()
    del _
    torch.cuda.empty_cache()
    first = run_arm('shared', rows, order, np.repeat(shared[:, :, None], 3, axis=2))
    if first != initial:
        raise SystemExit('shared initialization drifted')
    second = run_arm('independent', rows, order, independent)
    if second != initial:
        raise SystemExit('independent initialization drifted')
    (OUT / 'train_done.json').write_text(json.dumps(dict(
        steps=STEPS, arms=['shared', 'independent'], initial=initial,
        lambda_smooth=0.0, protocol_sha256=hashlib.sha256((OUT / 'protocol.json').read_bytes()).hexdigest(),
        excluded=protocol['evaluation']['excluded'])))


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
