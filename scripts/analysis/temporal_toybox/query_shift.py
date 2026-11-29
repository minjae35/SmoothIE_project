"""Gallery fixed, query azimuth moves by 5 degrees. No training.

Uses the saved ABO pooled features. Does not recompute the fixed-gap identity AP.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
NAMES = ('frozen', 'control', 'smooth')


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def decisions(z, gallery_angles):
    # z: (objects, 72, dim), gallery angles fixed.
    gallery = z[:, gallery_angles]
    objects, views, angles, dim = z.shape[0], z.shape[1], gallery.shape[1], z.shape[2]
    flat = gallery.reshape(objects * angles, dim)
    correct = np.empty((objects, views), dtype=bool)
    margin = np.empty((objects, views))
    for view in range(views):
        sims = z[:, view] @ flat.T
        sims = sims.reshape(objects, objects, angles)
        positive = sims[np.arange(objects), np.arange(objects)].max(1)
        negative = sims.max(2).copy()
        negative[np.arange(objects), np.arange(objects)] = -2
        negative = negative.max(1)
        margin[:, view] = positive - negative
        correct[:, view] = positive > negative
    return correct, margin


def pack(correct, margin, z):
    step = np.roll(correct, -1, axis=1)
    stay_right = correct & step
    lose = correct & ~step
    gain = ~correct & step
    stay_wrong = ~correct & ~step
    distance = 1 - np.sum(z * np.roll(z, -1, axis=1), axis=-1)
    on_gallery = np.arange(72) % 6 == 0
    off_one = np.isin(np.arange(72) % 6, (1, 5))
    return dict(
        error_rate=float((~correct).mean()),
        error_on_gallery_view=float((~correct[:, on_gallery]).mean()),
        error_one_step_off_gallery=float((~correct[:, off_one]).mean()),
        flips_per_step=float(lose.mean()),
        gains_per_step=float(gain.mean()),
        stable_correct=float(stay_right.mean()),
        stable_wrong=float(stay_wrong.mean()),
        margin=float(margin.mean()),
        margin_on_errors=None if (~correct).sum() == 0 else float(margin[~correct].mean()),
        distance_when_lost=None if lose.sum() == 0 else float(distance[lose].mean()),
        distance_when_kept=None if stay_right.sum() == 0 else float(distance[stay_right].mean()),
    )


def main():
    lock = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
    indices = np.array(lock['pose_indices'])
    gallery = list(range(0, 72, 6))
    out = dict(gallery_degrees=[5 * a for a in gallery], objects=int(len(indices)), note='gallery fixed; query moves 5 degrees')
    for name in NAMES:
        z = unit(np.asarray(np.load(OUT / f'{name}_pooled.npy', mmap_mode='r')[indices], dtype=np.float64))
        correct, margin = decisions(z, gallery)
        out[name] = pack(correct, margin, z)
    (OUT / 'query_shift.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
