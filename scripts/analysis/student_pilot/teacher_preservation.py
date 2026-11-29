"""Frozen versus the existing 5-shift teacher. Category and viewpoint only."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from eval_constrained_official import encode_single, five_view  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import official_crop  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402

OUT = ROOT / 'outputs/smoothie_analysis/smooth_distill/teacher_preservation'
LOCK = ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json'
CATALOG = ROOT / 'outputs/smoothie_train/pair_catalog.json'
OFFICIAL = ROOT / 'outputs/smoothie_analysis/smooth_distill/official_dev/report.json'


def unit_rows(values):
    values = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 1e-12)


def macro(correct, labels):
    labels = np.asarray(labels)
    return float(np.mean([correct[labels == group].mean() for group in np.unique(labels)]))


def category_bootstrap(teacher, frozen, labels):
    labels = np.asarray(labels)
    groups = {group: np.flatnonzero(labels == group) for group in np.unique(labels)}
    names = list(groups)
    rng = np.random.default_rng(0)
    draws = np.empty(10000, dtype=np.float64)
    for draw in range(10000):
        chosen = [
            groups[names[index]][rng.integers(0, len(groups[names[index]]))]
            for index in rng.integers(0, len(names), len(names))
        ]
        draws[draw] = float(np.mean(teacher[chosen] - frozen[chosen]))
    return {
        'object_mean': float((teacher - frozen).mean()),
        'ci95': [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
    }


def probe():
    return LogisticRegression(
        C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4, fit_intercept=True, random_state=0,
    )


def majority(model, views, label):
    predicted = model.predict(views)
    return float(np.mean(predicted == label) > 0.5)


def viewpoint_plan(lock):
    passed = {
        row['spin_id']: set(map(int, row['passed']))
        for row in json.loads(CATALOG.read_text())['spins']
    }
    plan = []
    for row in lock['pose_rows']:
        spin = row['spin_id']
        gallery = [azimuth for azimuth in range(0, 72, 6) if azimuth in passed[spin]]
        queries = [
            azimuth for azimuth in range(0, 72, 2)
            if azimuth % 6 and azimuth in passed[spin]
            and azimuth - azimuth % 6 in gallery and (azimuth - azimuth % 6 + 6) % 72 in gallery
        ]
        plan.append({'family': row['family'], 'spin_id': spin, 'gallery': gallery, 'queries': queries})
    queries = sum(len(row['queries']) for row in plan)
    if queries != 1145:
        raise SystemExit(f'viewpoint queries are {queries}, not the locked 1145')
    return plan


def needed_keys(lock, plan):
    squares = lock['squares']
    order = []
    seen = {}

    def add(spin, azimuth):
        key = (spin, int(azimuth))
        if key not in seen:
            if spin not in squares:
                raise SystemExit(f'missing crop square for {spin}')
            seen[key] = len(order)
            order.append(key)
        return seen[key]

    fit_local = [[add(spin, azimuth) for spin, azimuth in (lock['abo'][index] for index in row)] for row in lock['fit_indices']]
    cat_local = [[add(spin, azimuth) for spin, azimuth in (lock['abo'][index] for index in row)] for row in lock['cat_indices']]
    pose_local = []
    for row in plan:
        pose_local.append({
            'family': row['family'],
            'gallery': [add(row['spin_id'], azimuth) for azimuth in row['gallery']],
            'queries': [add(row['spin_id'], azimuth) for azimuth in row['queries']],
        })
    return order, fit_local, cat_local, pose_local


def encode_all(order, squares, benchmark):
    path_frozen = OUT / 'frozen.npy'
    path_teacher = OUT / 'teacher.npy'
    if path_frozen.exists() and path_teacher.exists() and not benchmark:
        frozen = np.load(path_frozen, mmap_mode='r')
        teacher = np.load(path_teacher, mmap_mode='r')
        if len(frozen) == len(order) and len(teacher) == len(order):
            return frozen, teacher, {'crop_seconds': 0.0, 'frozen_encode_seconds': 0.0, 'teacher_encode_seconds': 0.0, 'reused_feature_cache': True}
    work = order[:512] if benchmark else order
    frozen = np.lib.format.open_memmap(path_frozen, mode='w+', dtype=np.float32, shape=(len(work), 768))
    teacher = np.lib.format.open_memmap(path_teacher, mode='w+', dtype=np.float32, shape=(len(work), 768))
    timings = {'crop_seconds': 0.0, 'frozen_encode_seconds': 0.0, 'teacher_encode_seconds': 0.0, 'reused_feature_cache': False}
    cuts = [round(index * len(work) / 2) for index in range(3)]
    errors = []
    parts = []

    def run(gpu, start, stop):
        local = {'crop_seconds': 0.0, 'frozen_encode_seconds': 0.0, 'teacher_encode_seconds': 0.0}
        try:
            device = torch.device(f'cuda:{gpu}')
            torch.cuda.set_device(device)
            model = BlockStudent().to(device).eval()
            for cursor in range(start, stop, 128):
                chunk = work[cursor:min(cursor + 128, stop)]
                began = time.perf_counter()
                images = [official_crop(spin, azimuth, squares[spin]) for spin, azimuth in chunk]
                local['crop_seconds'] += time.perf_counter() - began
                began = time.perf_counter()
                single = unit_rows(encode_single(model, device, images))
                local['frozen_encode_seconds'] += time.perf_counter() - began
                began = time.perf_counter()
                shifted = five_view(model, device, images).astype(np.float32)
                local['teacher_encode_seconds'] += time.perf_counter() - began
                frozen[cursor:cursor + len(chunk)] = single
                teacher[cursor:cursor + len(chunk)] = shifted
                print(json.dumps({'gpu': gpu, 'done': cursor + len(chunk), 'stop': stop}), flush=True)
            del model
            torch.cuda.empty_cache()
            parts.append(local)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(gpu, cuts[gpu], cuts[gpu + 1])) for gpu in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    for key in timings:
        if key == 'reused_feature_cache':
            continue
        timings[key] = float(sum(part[key] for part in parts))
    frozen.flush()
    teacher.flush()
    return frozen, teacher, timings


def reused_metrics():
    report = json.loads(OFFICIAL.read_text())
    rows = {}
    for name in ('frozen', 'frozen_5view'):
        abo = report['abo_validation'][name]
        core = report['core50_development'][name]
        rows[name] = {
            'd5': abo['d5'],
            'd90': abo['d90']['mean'],
            'rank': abo['rank'],
            'variance': abo['variance'],
            'map': core['mAP'],
            'recall_at_1': core['recall_at_1'],
        }
    paired = report['core50_object_paired']['frozen_to_frozen_5view']
    rows['retrieval_teacher_minus_frozen'] = paired
    rows['source'] = str(OFFICIAL)
    return rows


def judge(category_point, category_ci, viewpoint_point, viewpoint_ci):
    if category_point < -0.01:
        category = 'loss'
    elif category_ci[0] >= -0.01:
        category = 'preserved'
    else:
        category = 'uncertain'
    if viewpoint_point > 0.5:
        viewpoint = 'loss'
    elif viewpoint_ci[1] <= 0.5:
        viewpoint = 'preserved'
    else:
        viewpoint = 'uncertain'
    if category == 'loss' or viewpoint == 'loss':
        overall = '허용치를 넘는 손실'
    elif category == 'preserved' and viewpoint == 'preserved':
        overall = '보존 근거 확보'
    else:
        overall = '불확실성으로 미확정'
    return {'category': category, 'viewpoint': viewpoint, 'overall': overall,
            'teacher_target_justified': overall == '보존 근거 확보'}


def main():
    benchmark = '--benchmark' in sys.argv
    protocol = json.loads((OUT / 'protocol.json').read_text())
    if not protocol['locked_before_category_or_viewpoint_scores']:
        raise SystemExit('the decision rule is not locked')
    lock = json.loads(LOCK.read_text())
    fit_ids = set(lock['fit_ids'])
    eval_ids = {row['family'] for row in lock['cat']}
    if fit_ids & eval_ids:
        raise SystemExit('fit and eval families overlap')
    plan = viewpoint_plan(lock)
    order, fit_local, cat_local, pose_local = needed_keys(lock, plan)
    print(json.dumps({
        'images': len(order),
        'fit_views': sum(len(row) for row in fit_local),
        'eval_views': sum(len(row) for row in cat_local),
        'viewpoint_queries': 1145,
        'families_fit': len(fit_ids),
        'families_eval': len(eval_ids),
    }), flush=True)
    squares = lock['squares']
    began = time.perf_counter()
    frozen, teacher, timings = encode_all(order, squares, benchmark)
    encode_elapsed = time.perf_counter() - began
    rate = len(frozen) / max(encode_elapsed, 1e-6)
    print(json.dumps({'encoded': int(len(frozen)), 'elapsed_seconds': encode_elapsed, 'images_per_second': rate, **timings}), flush=True)
    if benchmark:
        full = len(order) / rate
        print(json.dumps({'full_image_count': len(order), 'expected_encode_seconds': full}), flush=True)
        return
    if timings['reused_feature_cache']:
        encode_elapsed = 0.0
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_x_index = np.concatenate([np.asarray(row, dtype=np.int64) for row in fit_local])
    fit_y = np.concatenate([np.full(len(row), label) for row, label in zip(fit_local, lock['fit_labels'])])
    reports = {}
    correct = {}
    probe_seconds = 0.0
    for name, bank in (('frozen', frozen), ('teacher', teacher)):
        model = probe()
        fit_began = time.perf_counter()
        model.fit(np.asarray(bank[fit_x_index], dtype=np.float64), fit_y)
        probe_seconds += time.perf_counter() - fit_began
        if int(np.max(model.n_iter_)) >= 1000:
            raise SystemExit(f'{name} linear probe did not converge')
        flags = np.array([
            majority(model, np.asarray(bank[np.asarray(row, dtype=np.int64)], dtype=np.float64), label)
            for row, label in zip(cat_local, labels)
        ], dtype=np.float64)
        correct[name] = flags
        reports[name] = {
            'macro': macro(flags, labels),
            'object_mean': float(flags.mean()),
            'iterations': int(np.max(model.n_iter_)),
        }
    category_ci = category_bootstrap(correct['teacher'], correct['frozen'], labels)
    category_point = reports['teacher']['macro'] - reports['frozen']['macro']
    family_mae = {}
    for name, bank in (('frozen', frozen), ('teacher', teacher)):
        errors = []
        for spec, row in zip(plan, pose_local):
            gallery = np.asarray(bank[np.asarray(row['gallery'], dtype=np.int64)], dtype=np.float64)
            queries = np.asarray(bank[np.asarray(row['queries'], dtype=np.int64)], dtype=np.float64)
            chosen = np.asarray(spec['gallery'])[(queries @ gallery.T).argmax(1)]
            delta = np.abs(chosen - np.asarray(spec['queries']))
            errors.append(float(5 * np.minimum(delta, 72 - delta).mean()))
        family_mae[name] = np.asarray(errors, dtype=np.float64)
    families = [row['family'] for row in pose_local]
    viewpoint_delta = family_mean_delta(family_mae['frozen'], family_mae['teacher'], families, np.random.default_rng(0))
    verdict = judge(category_point, category_ci['ci95'], viewpoint_delta['point'], viewpoint_delta['ci95'])
    payload = {
        'protocol': protocol,
        'images': len(order),
        'encode_seconds': encode_elapsed,
        'encode_detail': timings,
        'probe_seconds': probe_seconds,
        'category': {
            'frozen_macro': reports['frozen']['macro'],
            'teacher_macro': reports['teacher']['macro'],
            'difference': category_point,
            'bootstrap': category_ci,
            'frozen_object_mean': reports['frozen']['object_mean'],
            'teacher_object_mean': reports['teacher']['object_mean'],
        },
        'viewpoint': {
            'frozen_mae': float(family_mae['frozen'].mean()),
            'teacher_mae': float(family_mae['teacher'].mean()),
            'difference': viewpoint_delta,
            'queries': 1145,
            'families': 64,
        },
        'reused': reused_metrics(),
        'verdict': verdict,
        'prototype_used_in_verdict': False,
        'student_failure_judgment': 'unchanged',
        'teacher_category_and_viewpoint_before_this_run': 'unconfirmed',
    }
    (OUT / 'report.json').write_text(json.dumps(payload, indent=1))
    print(json.dumps({
        'verdict': verdict,
        'category_difference': category_point,
        'viewpoint_difference': viewpoint_delta['point'],
        'probe_seconds': probe_seconds,
    }), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
