"""Fixed-checkpoint target error on this run's 6363 training images.

Reuses the logged monitor relatives. Does not train or touch downstream scores.
The 5-minute cap covers crop loading and the extra forwards.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts' / 'analysis' / 'student_pilot'), str(ROOT / 'scripts'), str(ROOT / 'src')]

from pilot_smooth_distill import BlockStudent  # noqa: E402
from student_joint import (  # noqa: E402
    CACHE,
    OUT,
    encode_monitor,
    load_manifest,
    load_records,
    load_role,
    manifest_views,
    relative_error,
    split_families,
    unit,
)

CAP_S = 300
LOGGED_MONITOR = {
    'frozen': 0.9999999403953552,
    'epoch1': 1.2722933292388916,
    'epoch20': 1.7889859676361084,
}


def sums(student, teacher, frozen):
    student, teacher, frozen = unit(student), unit(teacher), unit(frozen)
    absolute = float(np.sum((student - teacher) ** 2))
    base = float(np.sum((frozen - teacher) ** 2))
    if base <= 0:
        raise RuntimeError('frozen and teacher match, so the relative error is undefined')
    return {'absolute': absolute, 'relative': absolute / base, 'images': int(len(student))}


def main():
    started = time.perf_counter()
    manifest = load_manifest()
    monitor_names, train_names = split_families(manifest['families'])
    views = manifest_views(manifest)
    records = load_records()
    train_images, train_teacher, train_frozen = load_role(views, set(train_names), records)
    monitor_index = [index for index, view in enumerate(views) if view['family'] in set(monitor_names)]
    with np.load(CACHE) as stored:
        monitor_teacher = unit(np.array(stored['teacher'][monitor_index], copy=True))
        monitor_frozen = unit(np.array(stored['frozen'][monitor_index], copy=True))
    if len(train_images) != 6363 or len(monitor_index) != 732:
        raise SystemExit(f'unexpected split sizes {len(train_images)} {len(monitor_index)}')
    frozen_train = sums(train_frozen, train_teacher, train_frozen)
    frozen_monitor = sums(monitor_frozen, monitor_teacher, monitor_frozen)
    logged_gap = abs(relative_error(monitor_frozen, monitor_teacher, monitor_frozen) - LOGGED_MONITOR['frozen'])
    if logged_gap > 1e-5:
        raise SystemExit(f'cached Frozen monitor relative does not match the log, gap {logged_gap}')
    device = torch.device('cuda:0')
    model = BlockStudent().to(device).eval()
    rows = {'frozen': {'train': frozen_train, 'monitor': {
        'absolute': frozen_monitor['absolute'] * LOGGED_MONITOR['frozen'],
        'relative': LOGGED_MONITOR['frozen'],
        'images': 732,
        'source': 'logged relative times this split Frozen sum of squares',
    }}}
    checkpoints = {
        'epoch1': OUT / 'checkpoints/epoch1_step198.pt',
        'epoch20': OUT / 'checkpoints/epoch20_step3960.pt',
    }
    sampled = None
    for label, path in checkpoints.items():
        remaining = CAP_S - (time.perf_counter() - started)
        if remaining < 20:
            raise SystemExit(f'the 5-minute cap left {remaining:.1f}s before {label}')
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        model.load_trainable(ckpt['trainable'])
        encoded = encode_monitor(model, train_images, device)
        rows[label] = {
            'epoch': int(ckpt['epoch']),
            'step': int(ckpt['step']),
            'train': sums(encoded, train_teacher, train_frozen),
            'monitor': {
                'absolute': frozen_monitor['absolute'] * LOGGED_MONITOR[label],
                'relative': LOGGED_MONITOR[label],
                'images': 732,
                'source': 'logged eval-mode image-sum relative times this split Frozen sum of squares',
            },
        }
        print(json.dumps({'done': label, 'seconds': time.perf_counter() - started, 'train_relative': rows[label]['train']['relative']}), flush=True)
    payload = {
        'cap_seconds': CAP_S,
        'elapsed_seconds': time.perf_counter() - started,
        'sampled': sampled,
        'train_images': 6363,
        'monitor_images': 732,
        'batch_loss_saved': False,
        'criterion': 'image-sum of squared error after per-image L2 normalization; each split uses its own Frozen-to-teacher sum',
        'rows': rows,
        'joint_failure_judgment': 'unchanged',
    }
    (OUT / 'train_fit_check.json').write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
