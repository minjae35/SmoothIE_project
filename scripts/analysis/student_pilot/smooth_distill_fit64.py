"""One fixed-batch fit of the existing 5-shift student. No new objective."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from pilot_smooth_distill import (  # noqa: E402
    BATCH,
    CLIP,
    LR,
    OUT,
    WEIGHT_DECAY,
    BlockStudent,
    cosine_distill,
)
from pilot_whole_partial import fixed_crop, frame_path, load_manifest, load_records, uniform_average  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

FIT = OUT / 'fit64_check'
N = 64
BUDGET_S = 480


def unit(x):
    if isinstance(x, np.ndarray):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return F.normalize(x, dim=-1)


def relative_error(student, teacher, frozen):
    gap = np.sum((student - teacher) ** 2)
    base = np.sum((frozen - teacher) ** 2)
    if base <= 0:
        raise RuntimeError('frozen and teacher are identical, so the relative error is undefined')
    return float(gap / base), float(gap), float(base)


def encode_raw(model, images, device):
    rows = []
    model.eval()
    for start in range(0, len(images), BATCH):
        tensor = torch.stack([
            torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous()
            for image in images[start:start + BATCH]
        ])
        with torch.inference_mode():
            rows.append(model.encode_cls(normalize_uint8(tensor, device)).float().cpu())
    return torch.cat(rows).numpy()


def main():
    FIT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    views = []
    for family, row in manifest['families'].items():
        azimuths = set()
        for group in ('near', 'mid'):
            for pair in row.get(group, []):
                azimuths.update(int(value) for value in pair['views'])
        for azimuth in sorted(azimuths):
            views.append({'family': family, 'spin_id': row['spin_id'], 'azimuth': azimuth})
    if len(views) != 7095:
        raise SystemExit(f'training view order reconstructed {len(views)} rows, not the cached 7095')
    hold = set(manifest['internal_holdout_families'])
    picked = []
    seen = set()
    for index, row in enumerate(views):
        if row['family'] in seen or row['family'] in hold:
            continue
        seen.add(row['family'])
        picked.append((index, row))
        if len(picked) == N:
            break
    if len(picked) != N:
        raise SystemExit(f'expected {N} training families, found {len(picked)}')
    records = load_records()
    images = []
    for _index, row in picked:
        path = frame_path(row['spin_id'], row['azimuth'])
        if not path.exists():
            raise SystemExit(f'missing training frame {path}')
        whole, _mask, _info = fixed_crop(path, records[row['spin_id']]['square'])
        images.append(np.asarray(whole, dtype=np.uint8))
    chosen_index = np.array([index for index, _row in picked], dtype=np.int64)
    with np.load(OUT / 'teacher_features.npz') as stored:
        frozen = unit(np.array(stored['frozen'][chosen_index], copy=True))
        teacher = unit(np.array(stored['teacher'][chosen_index], copy=True))
        full = len(stored['teacher'])
    if full != len(views):
        raise SystemExit('teacher cache length does not match the training views')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    model = BlockStudent().to(device)
    started = time.perf_counter()

    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    recomputed = unit(uniform_average(encode, images[:4]))
    match = float((recomputed * teacher[:4]).sum(axis=1).min())
    if match < 0.999:
        raise SystemExit(f'cached teacher does not match the unshifted 5-shift average, min cosine {match}')
    initial = unit(encode_raw(model, images, device))
    start_ratio, start_gap, base_gap = relative_error(initial, teacher, frozen)
    start_cosine = float((initial * teacher).sum(axis=1).mean())
    frozen_match = float((initial * frozen).sum(axis=1).mean())
    curve = [{
        'step': 0, 'epoch': 0, 'loss': None, 'cosine': start_cosine,
        'relative_error': start_ratio, 'seconds': 0.0,
    }]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    step = 0
    order = np.arange(N)
    while time.perf_counter() - started < BUDGET_S and curve[-1]['relative_error'] > 0.1:
        begin = (step % (N // BATCH)) * BATCH
        index = order[begin:begin + BATCH]
        tensor = torch.stack([
            torch.from_numpy(np.array(images[int(i)], copy=True)).permute(2, 0, 1).contiguous() for i in index
        ])
        target = torch.from_numpy(teacher[index]).to(device)
        student = model.encode_cls(normalize_uint8(tensor, device))
        loss = cosine_distill(student, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, CLIP)
        optimizer.step()
        step += 1
        if step % (N // BATCH) == 0:
            current = unit(encode_raw(model, images, device))
            ratio, _, _ = relative_error(current, teacher, frozen)
            cosine = float((current * teacher).sum(axis=1).mean())
            row = {
                'step': step,
                'epoch': step // (N // BATCH),
                'loss': float(loss.detach()),
                'cosine': cosine,
                'relative_error': ratio,
                'seconds': time.perf_counter() - started,
            }
            curve.append(row)
            print(json.dumps(row), flush=True)
            model.train()
    elapsed = time.perf_counter() - started
    final = curve[-1]
    if final['relative_error'] <= 0.1:
        label = 'training_fit_possible'
    else:
        label = 'training_target_fit_failure'
    payload = {
        'label': label,
        'not_a_distillation_principle_or_smoothie_failure': True,
        'teacher_category_and_viewpoint_preservation': 'unconfirmed',
        'student_failure_judgment': 'unchanged',
        'bundle': {
            'images': N,
            'families': len({row['family'] for _index, row in picked}),
            'teacher_rows': chosen_index.tolist(),
            'input': 'the unshifted training image, shift (0, 0), repeated',
            'target': 'cached L2-normalized 5-shift teacher of that same image',
            'holdout_or_final_eval': False,
        },
        'teacher_recompute_min_cosine': match,
        'init_student_to_frozen_cosine': frozen_match,
        'denominator_sum_squared': base_gap,
        'start_relative_error': start_ratio,
        'end_relative_error': final['relative_error'],
        'end_cosine': final['cosine'],
        'steps': step,
        'seconds': elapsed,
        'budget_seconds': BUDGET_S,
        'criterion': 0.1,
        'objective': {'loss': 'mean 1 - cosine', 'lr': LR, 'weight_decay': WEIGHT_DECAY, 'batch': BATCH, 'clip': CLIP},
        'curve': curve,
    }
    (FIT / 'curve.json').write_text(json.dumps(payload, indent=1))
    print(json.dumps({key: payload[key] for key in ('label', 'start_relative_error', 'end_relative_error', 'end_cosine', 'steps', 'seconds')}), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
