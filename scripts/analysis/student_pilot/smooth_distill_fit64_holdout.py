"""Evaluate the 40-step fit on the existing development holdout. No extra steps."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts' / 'analysis' / 'student_pilot'), str(ROOT / 'scripts'), str(ROOT / 'src')]

from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from pilot_smooth_distill import BATCH, CLIP, LR, OUT, WEIGHT_DECAY, BlockStudent, cosine_distill, encode_units  # noqa: E402
from pilot_whole_partial import fixed_crop, frame_path, load_manifest, load_records, official_crop, uniform_average  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
import smooth_distill_fit64 as fit  # noqa: E402

FIT = OUT / 'fit64_check'
N = 64
STEPS = 40


def training_bundle(manifest):
    views = []
    for family, row in manifest['families'].items():
        azimuths = set()
        for group in ('near', 'mid'):
            for pair in row.get(group, []):
                azimuths.update(int(value) for value in pair['views'])
        for azimuth in sorted(azimuths):
            views.append({'family': family, 'spin_id': row['spin_id'], 'azimuth': azimuth})
    if len(views) != 7095:
        raise SystemExit(f'training view order reconstructed {len(views)} rows, not 7095')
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
        whole, _mask, _info = fixed_crop(frame_path(row['spin_id'], row['azimuth']), records[row['spin_id']]['square'])
        images.append(np.asarray(whole, dtype=np.uint8))
    index = np.array([item[0] for item in picked], dtype=np.int64)
    return images, index, [row['family'] for _index, row in picked], hold


def replay(images, teacher, frozen, device):
    model = BlockStudent().to(device)
    initial_state = model.trainable_state()

    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    recomputed = fit.unit(uniform_average(encode, images[:4]))
    match = float((recomputed * teacher[:4]).sum(axis=1).min())
    if match < 0.999:
        raise SystemExit(f'cached teacher mismatch, min cosine {match}')
    curve = []
    initial = fit.unit(fit.encode_raw(model, images, device))
    ratio, _, _ = fit.relative_error(initial, teacher, frozen)
    curve.append({'step': 0, 'relative_error': ratio, 'cosine': float((initial * teacher).sum(axis=1).mean())})
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    order = np.arange(N)
    for step in range(1, STEPS + 1):
        begin = ((step - 1) % (N // BATCH)) * BATCH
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
        if step % (N // BATCH) == 0:
            current = fit.unit(fit.encode_raw(model, images, device))
            current_ratio, _, _ = fit.relative_error(current, teacher, frozen)
            row = {
                'step': step,
                'relative_error': current_ratio,
                'cosine': float((current * teacher).sum(axis=1).mean()),
                'loss': float(loss.detach()),
            }
            curve.append(row)
            print(json.dumps(row), flush=True)
            model.train()
    return model, initial_state, curve, match


def holdout_images(manifest, fit_families):
    images = []
    families = []
    for row in manifest['hold_spins']:
        if row['family'] in fit_families:
            raise SystemExit(f"holdout family overlaps the fit: {row['family']}")
        for azimuth in range(72):
            if azimuth in ROI_AZIMUTHS or not frame_path(row['spin_id'], azimuth).exists():
                continue
            images.append(official_crop(row['spin_id'], azimuth, row['square']))
            families.append(row['family'])
    return images, families


def family_rows(student, teacher, frozen, families):
    rows = []
    for family in sorted(set(families)):
        mask = np.array([name == family for name in families])
        ratio, gap, base = fit.relative_error(student[mask], teacher[mask], frozen[mask])
        frozen_cosine = float((frozen[mask] * teacher[mask]).sum(axis=1).mean())
        student_cosine = float((student[mask] * teacher[mask]).sum(axis=1).mean())
        rows.append({
            'family': family,
            'images': int(mask.sum()),
            'relative_error': ratio,
            'change_from_frozen': ratio - 1.0,
            'cosine_frozen_to_teacher': frozen_cosine,
            'cosine_student_to_teacher': student_cosine,
            'cosine_change': student_cosine - frozen_cosine,
            'sum_squared_gap': gap,
            'sum_squared_frozen_gap': base,
        })
    return rows


def main():
    saved = json.loads((FIT / 'curve.json').read_text())
    manifest = load_manifest()
    images, chosen_index, fit_families, hold_names = training_bundle(manifest)
    if set(fit_families) & hold_names:
        raise SystemExit('fit families overlap the development holdout')
    with np.load(OUT / 'teacher_features.npz') as stored:
        frozen = fit.unit(np.array(stored['frozen'][chosen_index], copy=True))
        teacher = fit.unit(np.array(stored['teacher'][chosen_index], copy=True))
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    model, initial_state, curve, match = replay(images, teacher, frozen, device)
    reference = saved['curve']
    if len(curve) != len(reference):
        raise SystemExit(f'replay curve length {len(curve)} != saved {len(reference)}')
    diffs = [abs(row['relative_error'] - ref['relative_error']) for row, ref in zip(curve, reference)]
    max_diff = max(diffs)
    if max_diff > 1e-4:
        raise SystemExit(f'replay does not match the saved 40-step curve, max relative-error diff {max_diff}')
    trained_state = model.trainable_state()
    torch.save({'trainable': trained_state, 'steps': STEPS}, FIT / 'step40.pt')
    print('loading holdout', flush=True)
    hold_images, hold_families = holdout_images(manifest, set(fit_families))
    model.load_trainable(initial_state)
    model.eval()
    hold_frozen = encode_units(model, device, hold_images, False)
    hold_teacher = encode_units(model, device, hold_images, True)
    model.load_trainable(trained_state)
    model.eval()
    hold_student = encode_units(model, device, hold_images, False)
    pooled, pooled_gap, pooled_base = fit.relative_error(hold_student, hold_teacher, hold_frozen)
    by_family = family_rows(hold_student, hold_teacher, hold_frozen, hold_families)
    family_errors = np.array([row['relative_error'] for row in by_family])
    payload = {
        'weights': 'replay of the unsaved 40-step fit; curve matched before this eval',
        'curve_max_abs_relative_error_diff': max_diff,
        'teacher_recompute_min_cosine': match,
        'training_families': len(set(fit_families)),
        'holdout_families': len(by_family),
        'holdout_images': len(hold_images),
        'overlap_with_training_families': 0,
        'input': 'unshifted development-holdout crop',
        'target': 'L2-normalized 5-shift teacher of that same image',
        'pooled_relative_error': pooled,
        'pooled_sum_squared_gap': pooled_gap,
        'pooled_sum_squared_frozen_gap': pooled_base,
        'mean_family_relative_error': float(family_errors.mean()),
        'median_family_relative_error': float(np.median(family_errors)),
        'families_at_or_below_0_1': int(np.sum(family_errors <= 0.1)),
        'families_above_frozen_baseline': int(np.sum(family_errors > 1.0)),
        'mean_cosine_student_to_teacher': float((hold_student * hold_teacher).sum(axis=1).mean()),
        'mean_cosine_frozen_to_teacher': float((hold_frozen * hold_teacher).sum(axis=1).mean()),
        'same_0_1_training_bar_reached': bool(pooled <= 0.1),
        'reading': 'generalization of this 40-step target fit only',
        'student_failure_judgment': 'unchanged',
        'teacher_category_and_viewpoint_preservation': 'unconfirmed',
        'downstream_eval': False,
        'families': by_family,
    }
    (FIT / 'holdout_eval.json').write_text(json.dumps(payload, indent=1))
    print(json.dumps({
        'pooled_relative_error': pooled,
        'mean_family_relative_error': payload['mean_family_relative_error'],
        'families': len(by_family),
        'images': len(hold_images),
        'curve_max_abs_relative_error_diff': max_diff,
        'same_0_1_training_bar_reached': payload['same_0_1_training_bar_reached'],
    }), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
