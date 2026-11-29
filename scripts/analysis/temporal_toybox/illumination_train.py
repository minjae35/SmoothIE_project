"""Matched Mixed versus Illumination training. One seed, 4000 updates, no extra loss."""
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis/temporal_toybox'),
                str(ROOT / 'scripts/analysis/selective_seed0')]
import importlib.util
_spec = importlib.util.spec_from_file_location(
    'temporal_train', ROOT / 'scripts/analysis/temporal_toybox/train.py')
_temporal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_temporal)
Clips, fresh, forward, group_order = _temporal.Clips, _temporal.fresh, _temporal.forward, _temporal.group_order

RENDERS = Path('/dev/shm/smoothie_surface_v1/crop/renders')
CACHE = Path('/dev/shm/illumination_pairs')
OUT = ROOT / 'outputs/smoothie_analysis/illumination_pairs'
SHIFTS = ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3))
STEPS = 4000


def shift_white(image, dx, dy):
    out = np.full_like(image, 255)
    height, width = image.shape[:2]
    out[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)] = image[
        max(0, -dy):min(height, height - dy), max(0, -dx):min(width, width - dx)]
    return out


def read_png(archive, name):
    with Image.open(io.BytesIO(archive.read('rgb/' + name + '.png'))) as im:
        array = np.asarray(im.convert('RGB'), dtype=np.uint8)
    if array.shape != (336, 336, 3):
        raise RuntimeError(f'{name} is {array.shape}')
    return array


def view_pairs(meta):
    grouped = defaultdict(list)
    for name, view in meta['views'].items():
        grouped[(round(view['az']) % 360, view['el'], view['bg'])].append((view['light'], name))
    lights = []
    for key in sorted(grouped):
        found = defaultdict(list)
        for light, name in grouped[key]:
            found[light].append(name)
        if set(found) == {0, 1} and len(found[0]) == 1 and len(found[1]) == 1:
            lights.append((found[0][0], found[1][0]))
    fives = []
    for name, view in meta['views'].items():
        if not name.endswith('_d00'):
            continue
        other = name.replace('_d00', '_d05')
        pair = meta['views'][other]
        gap = min((view['az'] - pair['az']) % 360, (pair['az'] - view['az']) % 360)
        if view['light'] == pair['light'] and view['bg'] == pair['bg'] and abs(gap - 5) < 1e-3:
            fives.append((name, other))
    return lights, fives


def overlap_ok(train_ids, hold_ids):
    clips = json.loads((ROOT / 'outputs/smoothie_analysis/temporal_toybox/clips.json').read_text())
    manifest = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    trained = {(row['category'], str(row['object_id'])) for row in clips['clips']}
    evaluated = {(row['category'], str(row['id'])) for row in manifest['rows']}
    lock = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
    abo = {str(row['spin_id']) for row in lock['pose_rows']}
    dev = {path.stem for path in (RENDERS / 'dev').glob('*.zip')}
    report = dict(toybox_train_eval=len(trained & evaluated), abo_pose=len(abo & set(train_ids)),
                  dev_renders=len(dev & set(train_ids)), holdout_in_train=len(set(train_ids) & set(hold_ids)),
                  train_objects=len(trained), eval_objects=len(evaluated), abo_spins=len(abo))
    if any(report[key] for key in ('toybox_train_eval', 'abo_pose', 'dev_renders', 'holdout_in_train')):
        raise SystemExit('overlap is not empty: ' + json.dumps(report))
    return report


def build_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    zips = sorted((RENDERS / 'train').glob('*.zip'))
    if len(zips) != 1024:
        raise SystemExit(f'expected 1024 train renders, found {len(zips)}')
    hold_ids = [path.stem for path in zips[-64:]]
    train_ids = [path.stem for path in zips[:-64]]
    report = overlap_ok(train_ids, hold_ids)
    (OUT / 'overlap.json').write_text(json.dumps(report, indent=1))
    stamp = CACHE / 'ready.json'
    ready = (CACHE / 'train_light.npy').exists() and (CACHE / 'hold_light.npy').exists() and (CACHE / 'hold_five.npy').exists()
    if ready and np.load(CACHE / 'train_light.npy', mmap_mode='r').shape == (960, 12, 2, 336, 336, 3):
        return train_ids, hold_ids
    if stamp.exists() and json.loads(stamp.read_text()).get('train') == train_ids:
        return train_ids, hold_ids
    light = np.lib.format.open_memmap(CACHE / 'train_light.npy', mode='w+', dtype=np.uint8,
                                       shape=(960, 12, 2, 336, 336, 3))
    hold_light = np.lib.format.open_memmap(CACHE / 'hold_light.npy', mode='w+', dtype=np.uint8,
                                            shape=(64, 12, 2, 336, 336, 3))
    hold_five = np.lib.format.open_memmap(CACHE / 'hold_five.npy', mode='w+', dtype=np.uint8,
                                           shape=(64, 24, 2, 336, 336, 3))
    names = {'train': [], 'hold': []}
    begun = time.time()
    for index, path in enumerate(zips):
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read('meta.json'))
            lights, fives = view_pairs(meta)
            if len(lights) != 12 or len(fives) != 24:
                raise SystemExit(f'{path.stem} has {len(lights)} light pairs and {len(fives)} five-degree pairs')
            if index < 960:
                for pair_index, (left, right) in enumerate(lights):
                    light[index, pair_index, 0] = read_png(archive, left)
                    light[index, pair_index, 1] = read_png(archive, right)
                names['train'].append(lights)
            else:
                slot = index - 960
                for pair_index, (left, right) in enumerate(lights):
                    hold_light[slot, pair_index, 0] = read_png(archive, left)
                    hold_light[slot, pair_index, 1] = read_png(archive, right)
                for pair_index, (left, right) in enumerate(fives):
                    hold_five[slot, pair_index, 0] = read_png(archive, left)
                    hold_five[slot, pair_index, 1] = read_png(archive, right)
                names['hold'].append(dict(light=lights, five=fives))
        if index % 128 == 127:
            print(json.dumps(dict(decoded=index + 1, seconds=round(time.time() - begun, 1))), flush=True)
    light.flush()
    hold_light.flush()
    hold_five.flush()
    (CACHE / 'names.json').write_text(json.dumps(names))
    stamp.write_text(json.dumps(dict(train=train_ids, hold=hold_ids)))
    return train_ids, hold_ids


def differing(array):
    valid = np.zeros(array.shape[:2], dtype=bool)
    for index in range(array.shape[0]):
        gap = np.max(np.abs(array[index, :, 0].astype(np.int16) - array[index, :, 1].astype(np.int16)), axis=(1, 2, 3))
        valid[index] = gap > 0
    return valid


def schedule(rows, valid):
    toy = group_order(rows, count=2000)
    usable = np.flatnonzero(valid.any(1))
    if len(usable) < 4:
        raise SystemExit('not enough objects with a light change')
    rng = np.random.default_rng(1)
    plan = dict(obj=np.empty((2000, 4), np.int64), pair=np.empty((2000, 4), np.int64),
                anchor=rng.integers(0, 2, size=(2000, 4)),
                shift=rng.integers(0, len(SHIFTS), size=(2000, 4, 2)))
    for step in range(2000):
        picked = usable[rng.choice(len(usable), size=4, replace=False)]
        plan['obj'][step] = picked
        for slot, obj in enumerate(picked):
            choices = np.flatnonzero(valid[obj])
            plan['pair'][step, slot] = int(rng.choice(choices))
    np.savez(OUT / 'schedule.npz', toy=toy, **plan)
    return toy, plan


def objective(student, frozen, views):
    groups, tokens, dim = student.shape
    groups //= views
    student = student.reshape(groups, views, tokens, dim)
    frozen = frozen.reshape(groups, views, tokens, dim)
    valid = torch.ones(groups, views, 24, 24, device=student.device)
    from surface import pooled
    z = torch.stack([pooled(student[:, index], valid[:, index]) for index in range(views)], 1)
    cosine = (F.normalize(student, dim=-1) * F.normalize(frozen, dim=-1)).sum(-1)
    anchor = (1 - cosine - 0.2).relu().mean()
    left, right = (0, 2) if views == 3 else (0, 1)
    logits = z[:, left] @ z[:, right].T / 0.1
    labels = torch.arange(groups, device=student.device)
    rank = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return rank + 0.2 * anchor, rank


def objaverse_batch(light, plan, step, arm):
    images = []
    for slot in range(4):
        anchor = int(plan['anchor'][step, slot])
        image = light[int(plan['obj'][step, slot]), int(plan['pair'][step, slot])]
        second = anchor if arm == 'mixed' else 1 - anchor
        for view, which in ((image[anchor], 0), (image[second], 1)):
            dx, dy = SHIFTS[int(plan['shift'][step, slot, which])]
            images.append(shift_white(view, dx, dy))
    return torch.from_numpy(np.stack(images)).cuda()


def run_arm(arm, clips, toy, light, plan, initial):
    model, digest = fresh()
    if digest != initial:
        raise SystemExit(f'{arm} init {digest} differs from {initial}')
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=1e-4)
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    log = (folder / 'log.jsonl').open('w')
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        if step % 2 == 1:
            rgb = torch.from_numpy(np.ascontiguousarray(np.concatenate(
                [clips.example(int(index)) for index in toy[(step - 1) // 2]]))).cuda()
            views = 3
        else:
            rgb = objaverse_batch(light, plan, (step - 2) // 2, arm)
            views = 2
        student, frozen = forward(model, rgb)
        loss, rank = objective(student, frozen, views)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step == STEPS:
            log.write(json.dumps(dict(step=step, elapsed=round(time.time() - begun, 2), rank=float(rank))) + '\n')
            log.flush()
    elapsed = time.time() - begun
    torch.save(dict(model=model.lora_state(), step=STEPS, arm=arm, seed=0, initial=initial), folder / 'checkpoint.pt')
    (folder / 'finished.json').write_text(json.dumps(dict(step=STEPS, elapsed_s=elapsed, arm=arm)))
    log.close()
    del model, opt
    torch.cuda.empty_cache()
    return elapsed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prep = time.time()
    train_ids, hold_ids = build_cache()
    light = np.load(CACHE / 'train_light.npy', mmap_mode='r')
    valid = differing(light)
    hold_valid = differing(np.load(CACHE / 'hold_light.npy', mmap_mode='r'))
    np.save(CACHE / 'train_valid.npy', valid)
    np.save(CACHE / 'hold_valid.npy', hold_valid)
    rows = json.loads((ROOT / 'outputs/smoothie_analysis/temporal_toybox/clips.json').read_text())['clips']
    toy, plan = schedule(rows, valid)
    model, initial = fresh()
    del model
    torch.cuda.empty_cache()
    (OUT / 'split.json').write_text(json.dumps(dict(
        train=train_ids, hold=hold_ids, initial=initial, shifts=[list(item) for item in SHIFTS], steps=STEPS,
        train_objects_with_light=int(valid.any(1).sum()), hold_objects_with_light=int(hold_valid.any(1).sum()),
        train_pairs=int(valid.sum()))))
    prep_s = time.time() - prep
    elapsed = {}
    for arm in ('mixed', 'illum'):
        elapsed[arm] = run_arm(arm, Clips(rows), toy, light, plan, initial)
    (OUT / 'train_time.json').write_text(json.dumps(dict(prep_s=prep_s, train_s=elapsed, updates=STEPS)))
    print(json.dumps(dict(prep_s=prep_s, train_s=elapsed)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
