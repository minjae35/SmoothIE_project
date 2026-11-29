"""Additional development eval of the already selected Crop epoch-1 student.

This does not revise the operational R<1 skip or the earlier joint failure.
Only ABO validation and CORe50 development features are extracted unless both
published D5 and mAP conditions pass.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts' / 'analysis' / 'student_pilot'), str(ROOT / 'scripts'), str(ROOT / 'src')]

import student_joint as joint  # noqa: E402
import teacher_preservation as preserved  # noqa: E402
from eval_constrained_official import category_rows, d90_group_equal, encode_single, object_delta  # noqa: E402
from eval_frozen_baseline import _collapse_sample  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from select_smoothie import core50_protocol  # noqa: E402
from smoothie.engine.benchmarks import evaluate_core50  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402

OUT = ROOT / 'outputs/smoothie_analysis/smooth_distill/student_area_pilot/goal_eval'
PILOT = ROOT / 'outputs/smoothie_analysis/smooth_distill/student_area_pilot'
FIXED = ROOT / 'outputs/smoothie_analysis/smooth_distill/student_joint'
CHECKPOINT = PILOT / 'checkpoints/epoch1_step198.pt'
PROBE = 256


def write_protocol():
    protocol = {
        'locked_before_scores': True,
        'record': 'separate additional development evaluation',
        'does_not_revise': [
            'the area-pilot operational skip because monitor relative error was not below 1',
            'the fixed-input joint failure',
            'the area-pilot protocol',
        ],
        'checkpoint': 'crop epoch 1, step 198, only',
        'reselection': False,
        'training_minutes': 0,
        'first_stage': ['ABO validation D5', 'CORe50 development mAP'],
        'continuation': 'category and viewpoint only when both D5 and mAP conditions pass',
        'thresholds': {
            'd5': 'point reduction versus Frozen at least 5 percent and group-level CI upper of student-frozen < 0',
            'map': 'point gain versus Frozen at least 0.005 and object-level CI lower > 0',
            'category': 'stratified object CI lower of student-frozen >= -0.01',
            'viewpoint': 'family CI upper of student-frozen <= 0.5 degrees',
            'collapse': 'D90 ratio in [0.90, 1.10], rank and variance at least 0.90 of Frozen',
        },
        'collapse_role': 'reported from the ABO features already extracted; it does not add a continuation rule',
        'reuse': ['published Frozen aggregates', 'published 5-shift aggregates', 'fixed-input student report', 'Frozen feature caches'],
        'preprocessing': 'unchanged 224 CLS path, official or fixed crop, query and gallery composition',
        'excluded': ['ALOI', 'Toybox 73', 'official test', 'DAVIS', '336 patch pooling', 'another crop', 'another learning rate', 'another loss', 'another architecture'],
        'scope': 'one already selected checkpoint; a miss is not evidence that distillation or SmoothIE is impossible',
    }
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=1))
    return protocol


def load_student(device):
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    if int(ckpt['epoch']) != 1 or int(ckpt['step']) != 198:
        raise SystemExit(f'refusing a checkpoint that is not epoch 1 step 198: {ckpt["epoch"]} {ckpt["step"]}')
    model = BlockStudent().to(device)
    model.load_trainable(ckpt['trainable'])
    model.eval()
    return model


def encode_keys(model, device, keys, image_of, matrix_path, on_probe=None):
    matrix = np.lib.format.open_memmap(matrix_path, mode='w+', dtype=np.float32, shape=(len(keys), 768))
    started = time.perf_counter()
    speed = None
    for start in range(0, len(keys), 64):
        chunk = keys[start:start + 64]
        rows = encode_single(model, device, [image_of(key) for key in chunk])
        matrix[start:start + len(chunk)] = rows
        done = start + len(chunk)
        if speed is None and done >= PROBE and on_probe is not None:
            elapsed = time.perf_counter() - started
            speed = on_probe(done, elapsed)
    matrix.flush()
    return speed, time.perf_counter() - started


def score_primary(student_abo, frozen_abo, protocol, published, student_core, frozen_core, core_protocol, official):
    frozen_groups = joint.per_group_d5(protocol, frozen_abo)
    student_groups = joint.per_group_d5(protocol, student_abo)
    frozen_d5 = float(np.mean(list(frozen_groups.values())))
    student_d5 = float(np.mean(list(student_groups.values())))
    joint.require_close('D5', frozen_d5, published['d5'])
    ids = sorted(frozen_groups)
    d5_delta = family_mean_delta(
        np.array([frozen_groups[i] for i in ids]),
        np.array([student_groups[i] for i in ids]),
        ids,
        np.random.default_rng(0),
    )
    metas = [json.loads(path.read_text()) for path in sorted((joint.BASE / 'abo_cache').glob('*.json'))]
    frozen_d90 = d90_group_equal(protocol, frozen_abo)['mean']
    student_d90 = d90_group_equal(protocol, student_abo)['mean']
    frozen_collapse = _collapse_sample(frozen_abo, metas)
    student_collapse = _collapse_sample(student_abo, metas)
    joint.require_close('D90', frozen_d90, published['d90']['mean'])
    joint.require_close('rank', frozen_collapse['normalized_effective_rank'], published['rank'])
    joint.require_close('variance', frozen_collapse['mean_variance'], published['variance'])
    frozen_rows = category_rows(core_protocol, frozen_core)
    student_rows = category_rows(core_protocol, student_core)
    frozen_map = evaluate_core50(core_protocol, frozen_core)['same_category']
    student_map = evaluate_core50(core_protocol, student_core)['same_category']
    joint.require_close('mAP', frozen_map['mAP'], official['core50_development']['frozen']['mAP'])
    map_delta = object_delta(frozen_rows, student_rows, 'mAP')
    recall_delta = object_delta(frozen_rows, student_rows, 'recall_at_1')
    reduction = (published['d5'] - student_d5) / published['d5']
    d5_pass = bool(reduction >= 0.05 and d5_delta['ci95'][1] < 0)
    map_pass = bool(map_delta['point'] >= 0.005 and map_delta['ci95'][0] > 0)
    d90_ratio = student_d90 / published['d90']['mean']
    rank_ratio = student_collapse['normalized_effective_rank'] / published['rank']
    variance_ratio = student_collapse['mean_variance'] / published['variance']
    return {
        'd5': {'frozen': published['d5'], 'student': student_d5, 'reduction': reduction, 'difference': d5_delta, 'pass': d5_pass},
        'map': {'frozen': frozen_map['mAP'], 'student': student_map['mAP'], 'difference': map_delta, 'pass': map_pass},
        'recall_at_1': {'frozen': frozen_map['recall_at_1'], 'student': student_map['recall_at_1'], 'difference': recall_delta, 'gated': False},
        'd90': {'frozen': published['d90']['mean'], 'student': student_d90, 'ratio': d90_ratio},
        'rank': {'frozen': published['rank'], 'student': student_collapse['normalized_effective_rank'], 'ratio': rank_ratio},
        'variance': {'frozen': published['variance'], 'student': student_collapse['mean_variance'], 'ratio': variance_ratio},
        'collapse_pass': bool(0.90 <= d90_ratio <= 1.10 and rank_ratio >= 0.90 and variance_ratio >= 0.90),
        'both_primary_pass': bool(d5_pass and map_pass),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = write_protocol()
    if not protocol['locked_before_scores']:
        raise SystemExit('the additional evaluation is not locked')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    official = json.loads(joint.OFFICIAL.read_text())
    published = official['abo_validation']['frozen']
    abo_protocol = joint._protocol_from_cache()
    records = joint.val_records()
    with np.load(joint.BASE / 'features/dinov2_vitb14/fixed.npz') as stored:
        abo_keys = [str(key) for key in stored['keys']]
        frozen_abo = joint.feature_dict(abo_keys, np.array(stored['features'], copy=True))
    with np.load(joint.BASE / 'features/dinov2_vitb14/core50.npz') as stored:
        core_keys = [str(key) for key in stored['keys']]
        frozen_core = joint.feature_dict(core_keys, np.array(stored['features'], copy=True))
    core_images = {}
    for path in sorted((joint.BASE / 'core50_cache').glob('*.npz')):
        with np.load(path) as data:
            for image, key in zip(data['images'], data['keys']):
                core_images[str(key)] = np.asarray(image, dtype=np.uint8)
    if set(core_images) != set(core_keys):
        raise SystemExit('CORe50 images and Frozen features do not have the same frames')
    lock = json.loads(preserved.LOCK.read_text())
    dev_order, _fit, _cat, _pose = preserved.needed_keys(lock, preserved.viewpoint_plan(lock))
    plan = {
        'abo_images': len(abo_keys),
        'core_images': len(core_keys),
        'conditional_category_viewpoint_images': len(dev_order),
        'training_minutes': 0,
        'conditional_images_not_extracted_unless_both_pass': True,
    }
    (OUT / 'extraction_plan.json').write_text(json.dumps(plan, indent=1))
    print(json.dumps({'plan': plan}), flush=True)
    probe = BlockStudent().to(device).eval()
    sample = []
    for key in abo_keys[:16]:
        spin, azimuth = key.split(':')
        sample.append((joint.val_crop(spin, int(azimuth), records[spin]['square']), key))
    checked = joint.encode_pairs(probe, device, sample)
    cosines = [float(np.dot(joint.unit(checked[key][None])[0], joint.unit(frozen_abo[key][None])[0])) for _image, key in sample]
    if min(cosines) < 0.999:
        raise SystemExit(f'validation crops do not match the published Frozen features, min cosine {min(cosines)}')
    del probe, checked
    model = load_student(device)

    def abo_image(key):
        spin, azimuth = key.split(':')
        return joint.val_crop(spin, int(azimuth), records[spin]['square'])

    def on_probe(done, elapsed):
        rate = done / elapsed
        remaining = len(abo_keys) - done + len(core_keys)
        speed = {
            'measured_images': done,
            'measured_seconds': elapsed,
            'images_per_second': rate,
            'projected_seconds_for_remaining_abo_and_core': remaining / rate,
        }
        plan['measured_speed'] = speed
        (OUT / 'extraction_plan.json').write_text(json.dumps(plan, indent=1))
        print(json.dumps({'speed': speed}), flush=True)
        return speed

    speed, abo_seconds = encode_keys(model, device, abo_keys, abo_image, OUT / 'abo_student.npy', on_probe)
    student_abo = joint.feature_dict(abo_keys, np.array(np.load(OUT / 'abo_student.npy', mmap_mode='r'), copy=True))
    _core_speed, core_seconds = encode_keys(model, device, core_keys, core_images.__getitem__, OUT / 'core_student.npy')
    student_core = joint.feature_dict(core_keys, np.array(np.load(OUT / 'core_student.npy', mmap_mode='r'), copy=True))
    primary = score_primary(student_abo, frozen_abo, abo_protocol, published, student_core, frozen_core, core50_protocol(), official)
    fixed = json.loads((FIXED / 'report.json').read_text())['evaluation']
    pilot = json.loads((PILOT / 'report.json').read_text())
    teacher = official['abo_validation']['frozen_5view']
    teacher_core = official['core50_development']['frozen_5view']
    report = {
        'record': 'separate additional development evaluation',
        'training_minutes': 0,
        'checkpoint': str(CHECKPOINT),
        'epoch': 1,
        'step': 198,
        'operational_skip_unchanged': True,
        'previous_joint_failure': 'unchanged',
        'teacher_target_error': {
            'source': 'the area-pilot fixed-input eval of this same checkpoint',
            'train_relative': pilot['selected']['train_relative_error'],
            'monitor_relative': pilot['selected']['monitor_relative_error'],
        },
        'extraction': {
            'abo_images': len(abo_keys),
            'core_images': len(core_keys),
            'abo_seconds': abo_seconds,
            'core_seconds': core_seconds,
            'speed': speed,
            'frozen_match_min_cosine': min(cosines),
        },
        'smoothie_goal': primary,
        'reused': {
            'frozen': {'d5': published['d5'], 'map': official['core50_development']['frozen']['mAP']},
            'five_shift': {'d5': teacher['d5'], 'map': teacher_core['mAP']},
            'fixed_input_student': {
                'd5': fixed['d5']['student'],
                'd5_reduction': fixed['d5']['reduction'],
                'd5_ci95': fixed['d5']['difference']['ci95'],
                'map': fixed['map']['student'],
                'map_difference': fixed['map']['difference']['point'],
                'map_ci95': fixed['map']['difference']['ci95'],
            },
        },
        'category_viewpoint': None,
    }
    (OUT / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({'both_primary_pass': primary['both_primary_pass'], 'd5_pass': primary['d5']['pass'], 'map_pass': primary['map']['pass'],
                      'd5': primary['d5']['student'], 'map': primary['map']['student']}), flush=True)
    if not primary['both_primary_pass']:
        print(json.dumps({'goal_done': True, 'continued': False}), flush=True)
        return
    readout_started = time.perf_counter()
    plan_rows = preserved.viewpoint_plan(lock)
    order, fit_local, cat_local, pose_local = preserved.needed_keys(lock, plan_rows)
    squares = lock['squares']
    bank = np.lib.format.open_memmap(OUT / 'student_dev.npy', mode='w+', dtype=np.float32, shape=(len(order), 768))
    for start in range(0, len(order), 128):
        chunk = order[start:start + 128]
        encoded = joint.unit(encode_single(model, device, [preserved.official_crop(spin, azimuth, squares[spin]) for spin, azimuth in chunk]))
        bank[start:start + len(chunk)] = encoded
    bank.flush()
    frozen_bank = np.load(preserved.OUT / 'frozen.npy', mmap_mode='r')
    if len(frozen_bank) != len(order):
        raise RuntimeError('the saved Frozen development features do not match this key order')
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_index = np.concatenate([np.asarray(row, dtype=np.int64) for row in fit_local])
    fit_y = np.concatenate([np.full(len(row), label) for row, label in zip(fit_local, lock['fit_labels'])])
    flags = {}
    for name, source in (('frozen', frozen_bank), ('student', bank)):
        classifier = preserved.probe()
        classifier.fit(np.asarray(source[fit_index], dtype=np.float64), fit_y)
        if int(np.max(classifier.n_iter_)) >= 1000:
            raise RuntimeError(f'{name} category probe did not converge')
        flags[name] = np.array([
            preserved.majority(classifier, np.asarray(source[np.asarray(row, dtype=np.int64)], dtype=np.float64), label)
            for row, label in zip(cat_local, labels)
        ], dtype=np.float64)
    category_point = preserved.macro(flags['student'], labels) - preserved.macro(flags['frozen'], labels)
    category_ci = preserved.category_bootstrap(flags['student'], flags['frozen'], labels)
    joint.require_close('category', preserved.macro(flags['frozen'], labels), json.loads(joint.TEACHER_REPORT.read_text())['category']['frozen_macro'], tol=1e-6)
    family_mae = {}
    for name, source in (('frozen', frozen_bank), ('student', bank)):
        errors = []
        for spec, row in zip(plan_rows, pose_local):
            gallery = np.asarray(source[np.asarray(row['gallery'], dtype=np.int64)], dtype=np.float64)
            queries = np.asarray(source[np.asarray(row['queries'], dtype=np.int64)], dtype=np.float64)
            chosen = np.asarray(spec['gallery'])[(queries @ gallery.T).argmax(1)]
            delta = np.abs(chosen - np.asarray(spec['queries']))
            errors.append(float(5 * np.minimum(delta, 72 - delta).mean()))
        family_mae[name] = np.asarray(errors, dtype=np.float64)
    viewpoint = family_mean_delta(family_mae['frozen'], family_mae['student'], [row['family'] for row in pose_local], np.random.default_rng(0))
    joint.require_close('viewpoint', float(family_mae['frozen'].mean()), json.loads(joint.TEACHER_REPORT.read_text())['viewpoint']['frozen_mae'], tol=1e-4)
    report['category_viewpoint'] = {
        'images': len(order),
        'seconds': time.perf_counter() - readout_started,
        'category': {
            'frozen': preserved.macro(flags['frozen'], labels),
            'student': preserved.macro(flags['student'], labels),
            'difference': category_point,
            'bootstrap': category_ci,
            'pass': bool(category_ci['ci95'][0] >= -0.01),
        },
        'viewpoint': {
            'frozen': float(family_mae['frozen'].mean()),
            'student': float(family_mae['student'].mean()),
            'difference': viewpoint,
            'pass': bool(viewpoint['ci95'][1] <= 0.5),
        },
    }
    (OUT / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({'goal_done': True, 'continued': True, 'category_pass': report['category_viewpoint']['category']['pass'],
                      'viewpoint_pass': report['category_viewpoint']['viewpoint']['pass']}), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
