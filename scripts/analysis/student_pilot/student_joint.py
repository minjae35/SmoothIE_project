"""Train one Frozen-initialized student on same-image 5-shift targets, then score it once."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts' / 'analysis' / 'student_pilot'), str(ROOT / 'scripts'), str(ROOT / 'src')]

from smoothie.storage import ensure_free_bytes, keep_best_and_last  # noqa: E402
from eval_constrained_official import category_rows, d90_group_equal, encode_single, object_delta  # noqa: E402
from eval_frozen_baseline import _collapse_sample, _protocol_from_cache, val_records  # noqa: E402
from pilot_smooth_distill import BATCH, CLIP, LR, WEIGHT_DECAY, BlockStudent, cosine_distill  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    crop_square,
    fit_white_canvas,
    fixed_crop,
    frame_path,
    load_manifest,
    load_records,
    to_tensor,
    uniform_average,
)
from select_smoothie import core50_protocol  # noqa: E402
from smoothie.data.store import abo_image_path  # noqa: E402
from smoothie.engine.benchmarks import _distance, abo_pair_index, evaluate_abo, evaluate_core50  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
import teacher_preservation as preserved  # noqa: E402

OUT = ROOT / 'outputs/smoothie_analysis/smooth_distill/student_joint'
CACHE = ROOT / 'outputs/smoothie_analysis/smooth_distill/teacher_features.npz'
BASE = ROOT / 'outputs/frozen_baseline'
TEACHER_REPORT = ROOT / 'outputs/smoothie_analysis/smooth_distill/teacher_preservation/report.json'
OFFICIAL = ROOT / 'outputs/smoothie_analysis/smooth_distill/official_dev/report.json'
MARKS = {1, 2, 5, 10, 20}
BUDGET = 3600


def unit(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def relative_error(student, teacher, frozen):
    student, teacher, frozen = unit(student), unit(teacher), unit(frozen)
    base = float(np.sum((frozen - teacher) ** 2))
    if base <= 0:
        raise RuntimeError('frozen and teacher match, so the relative error is undefined')
    return float(np.sum((student - teacher) ** 2) / base)


def manifest_views(manifest):
    views = []
    for family, row in manifest['families'].items():
        azimuths = set()
        for group in ('near', 'mid'):
            for pair in row.get(group, []):
                azimuths.update(int(value) for value in pair['views'])
        for azimuth in sorted(azimuths):
            views.append({'family': family, 'spin_id': row['spin_id'], 'azimuth': azimuth})
    if len(views) != 7095:
        raise SystemExit(f'manifest views are {len(views)}, not 7095')
    return views


def split_families(names):
    names = sorted(names)
    if len(names) != 162:
        raise SystemExit(f'expected 162 training families, found {len(names)}')
    picked = np.random.default_rng(0).permutation(len(names))
    monitor = [names[int(index)] for index in picked[:16]]
    train = [names[int(index)] for index in picked[16:]]
    if set(monitor) & set(train) or len(monitor) != 16 or len(train) != 146:
        raise SystemExit('the monitor split is not 16 and 146 disjoint families')
    return monitor, train


def load_role(views, role, records):
    chosen = [index for index, view in enumerate(views) if view['family'] in role]
    images = []
    for index in chosen:
        view = views[index]
        whole, _mask, _info = fixed_crop(frame_path(view['spin_id'], view['azimuth']), records[view['spin_id']]['square'])
        images.append(np.asarray(whole, dtype=np.uint8))
    with np.load(CACHE) as stored:
        if len(stored['teacher']) != len(views):
            raise SystemExit('teacher cache does not match the manifest views')
        teacher = np.array(stored['teacher'][chosen], copy=True)
        frozen = np.array(stored['frozen'][chosen], copy=True)
    return images, unit(teacher), unit(frozen)


def save_checkpoint(path, model, optimizer, rng, epoch, step, relative):
    torch.save({
        'trainable': model.trainable_state(),
        'optimizer': optimizer.state_dict(),
        'numpy_rng': rng.bit_generator.state,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(),
        'epoch': epoch,
        'step': step,
        'monitor_relative_error': relative,
    }, path)


def encode_monitor(model, images, device):
    model.eval()
    rows = []
    for start in range(0, len(images), 64):
        tensor = torch.stack([to_tensor(image) for image in images[start:start + 64]])
        with torch.inference_mode():
            rows.append(model.encode_cls(normalize_uint8(tensor, device)).float().cpu())
    model.train()
    return unit(torch.cat(rows).numpy())


def per_group_d5(protocol, features):
    grouped = {}
    for group_id, spin_id, _a, _b, offset, name, key_a, key_b in abo_pair_index(protocol):
        if offset != 5 or name != 'small':
            continue
        grouped.setdefault(group_id, {}).setdefault(spin_id, []).append(_distance(features, key_a, key_b))
    return {group_id: float(np.mean([float(np.mean(distances)) for distances in spins.values()])) for group_id, spins in grouped.items()}


def val_crop(spin_id, azimuth, square):
    path = abo_image_path(f'{spin_id[:2]}/{spin_id}/{spin_id}_{azimuth:02d}.jpg')
    if 'eligible/val' not in path.as_posix():
        raise RuntimeError(f'refusing a non-validation frame {path}')
    with Image.open(path) as image:
        canvas = fit_white_canvas(image.convert('RGB'))
    origin_x, origin_y, side = (float(value) for value in square)
    return np.asarray(crop_square(canvas, origin_x, origin_y, side), dtype=np.uint8)


def feature_dict(keys, matrix):
    if len(keys) != len(matrix):
        raise RuntimeError('feature keys and rows differ')
    return {str(key): matrix[index] for index, key in enumerate(keys)}


def encode_pairs(model, device, pairs):
    rows = []
    for start in range(0, len(pairs), 64):
        images = [image for image, _key in pairs[start:start + 64]]
        rows.append(encode_single(model, device, images))
    matrix = np.concatenate(rows, axis=0) if rows else np.zeros((0, 768), np.float32)
    return feature_dict([key for _image, key in pairs], matrix)


def train(model, optimizer, rng, images, teacher, monitor_images, monitor_teacher, monitor_frozen, device):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    count = len(images)
    steps_per_epoch = count // BATCH
    if steps_per_epoch < 1:
        raise SystemExit('the training set is smaller than one batch')
    model.train()
    started = time.perf_counter()
    step = 0
    history = []
    scored = []
    best = None
    speed = None
    epoch_done = 0
    stopped_for_time = False
    for epoch in range(1, 21):
        order = rng.permutation(count)[:steps_per_epoch * BATCH]
        for start in range(0, len(order), BATCH):
            if time.perf_counter() - started >= BUDGET:
                stopped_for_time = True
                break
            index = order[start:start + BATCH]
            tensor = torch.stack([to_tensor(images[int(i)]) for i in index])
            target = torch.from_numpy(np.array(teacher[index], copy=True)).to(device)
            student = model.encode_cls(normalize_uint8(tensor, device))
            loss = cosine_distill(student, target)
            if not torch.isfinite(loss):
                raise RuntimeError('the training loss is not finite')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, CLIP)
            optimizer.step()
            step += 1
            history.append({'step': step, 'epoch': epoch, 'loss': float(loss.detach())})
            if step == 100:
                elapsed = time.perf_counter() - started
                speed = {'steps': 100, 'seconds': elapsed, 'steps_per_second': 100 / elapsed,
                         'projected_seconds_for_20_epochs': elapsed / 100 * 20 * steps_per_epoch}
                print(json.dumps({'speed': speed}), flush=True)
        if stopped_for_time or epoch in MARKS:
            current = encode_monitor(model, monitor_images, device)
            error = relative_error(current, monitor_teacher, monitor_frozen)
            row = {'epoch': epoch, 'step': step, 'monitor_relative_error': error, 'time_stop': stopped_for_time,
                   'seconds': time.perf_counter() - started}
            is_new_best = best is None or error < best['monitor_relative_error']
            kept = keep_best_and_last(
                lambda path: save_checkpoint(path, model, optimizer, rng, epoch, step, error),
                OUT / 'last.pt', OUT / 'best.pt', is_new_best)
            if is_new_best:
                best = dict(row)
            best['path'] = str(kept if is_new_best else OUT / 'best.pt')
            keep_this = stopped_for_time or epoch == max(MARKS) or is_new_best
            scored.append({**row, 'path': str(OUT / 'last.pt') if keep_this else None, 'weights_retained': keep_this})
            print(json.dumps(row), flush=True)
        epoch_done = epoch
        if stopped_for_time:
            break
    return {
        'seconds': time.perf_counter() - started,
        'epochs': epoch_done,
        'updates': step,
        'steps_per_epoch': steps_per_epoch,
        'speed': speed,
        'history_tail': history[-1] if history else None,
        'scored': scored,
        'selected': best,
        'time_stop': stopped_for_time,
    }


def require_close(name, found, published, tol=1e-4):
    if abs(found - published) > tol:
        raise RuntimeError(f'recomputed Frozen {name} {found} does not match the published {published}')


def evaluate(model, device):
    official = json.loads(OFFICIAL.read_text())
    published = official['abo_validation']['frozen']
    protocol = _protocol_from_cache()
    records = val_records()
    with np.load(BASE / 'features/dinov2_vitb14/fixed.npz') as stored:
        frozen_keys = [str(key) for key in stored['keys']]
        frozen_abo = feature_dict(frozen_keys, np.array(stored['features'], copy=True))
    sample = []
    for key in frozen_keys[:16]:
        spin, azimuth = key.split(':')
        sample.append((val_crop(spin, int(azimuth), records[spin]['square']), key))
    probe = BlockStudent().to(device).eval()
    checked = encode_pairs(probe, device, sample)
    cosines = []
    for image, key in sample:
        left = unit(checked[key][None])[0]
        right = unit(frozen_abo[key][None])[0]
        cosines.append(float(np.dot(left, right)))
    if min(cosines) < 0.999:
        raise RuntimeError(f'validation crops do not match the published Frozen features, min cosine {min(cosines)}')
    del probe
    pairs = [(val_crop(key.split(':')[0], int(key.split(':')[1]), records[key.split(':')[0]]['square']), key) for key in frozen_keys]
    student_abo = encode_pairs(model, device, pairs)
    del pairs
    frozen_groups = per_group_d5(protocol, frozen_abo)
    student_groups = per_group_d5(protocol, student_abo)
    frozen_d5 = float(np.mean(list(frozen_groups.values())))
    student_d5 = float(np.mean(list(student_groups.values())))
    require_close('D5', frozen_d5, published['d5'])
    ids = sorted(frozen_groups)
    d5_delta = family_mean_delta(np.array([frozen_groups[i] for i in ids]), np.array([student_groups[i] for i in ids]), ids, np.random.default_rng(0))
    metas = [json.loads(path.read_text()) for path in sorted((BASE / 'abo_cache').glob('*.json'))]
    frozen_d90 = d90_group_equal(protocol, frozen_abo)['mean']
    student_d90 = d90_group_equal(protocol, student_abo)['mean']
    frozen_collapse = _collapse_sample(frozen_abo, metas)
    student_collapse = _collapse_sample(student_abo, metas)
    require_close('D90', frozen_d90, published['d90']['mean'])
    require_close('rank', frozen_collapse['normalized_effective_rank'], published['rank'])
    require_close('variance', frozen_collapse['mean_variance'], published['variance'])
    core_protocol = core50_protocol()
    with np.load(BASE / 'features/dinov2_vitb14/core50.npz') as stored:
        core_keys = [str(key) for key in stored['keys']]
        frozen_core = feature_dict(core_keys, np.array(stored['features'], copy=True))
    images = {}
    for path in sorted((BASE / 'core50_cache').glob('*.npz')):
        with np.load(path) as data:
            for image, key in zip(data['images'], data['keys']):
                images[str(key)] = np.asarray(image, dtype=np.uint8)
    if set(images) != set(core_keys):
        raise RuntimeError('CORe50 images and Frozen features do not have the same frames')
    student_core = encode_pairs(model, device, [(images[key], key) for key in core_keys])
    frozen_rows = category_rows(core_protocol, frozen_core)
    student_rows = category_rows(core_protocol, student_core)
    frozen_map = evaluate_core50(core_protocol, frozen_core)['same_category']
    student_map = evaluate_core50(core_protocol, student_core)['same_category']
    require_close('mAP', frozen_map['mAP'], official['core50_development']['frozen']['mAP'])
    map_delta = object_delta(frozen_rows, student_rows, 'mAP')
    recall_delta = object_delta(frozen_rows, student_rows, 'recall_at_1')
    lock = json.loads(preserved.LOCK.read_text())
    plan = preserved.viewpoint_plan(lock)
    order, fit_local, cat_local, pose_local = preserved.needed_keys(lock, plan)
    squares = lock['squares']
    bank = np.lib.format.open_memmap(OUT / 'student_dev.npy', mode='w+', dtype=np.float32, shape=(len(order), 768))
    for start in range(0, len(order), 128):
        chunk = order[start:start + 128]
        encoded = unit(encode_single(model, device, [preserved.official_crop(spin, azimuth, squares[spin]) for spin, azimuth in chunk]))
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
    require_close('category', preserved.macro(flags['frozen'], labels), json.loads(TEACHER_REPORT.read_text())['category']['frozen_macro'], tol=1e-6)
    family_mae = {}
    for name, source in (('frozen', frozen_bank), ('student', bank)):
        errors = []
        for spec, row in zip(plan, pose_local):
            gallery = np.asarray(source[np.asarray(row['gallery'], dtype=np.int64)], dtype=np.float64)
            queries = np.asarray(source[np.asarray(row['queries'], dtype=np.int64)], dtype=np.float64)
            chosen = np.asarray(spec['gallery'])[(queries @ gallery.T).argmax(1)]
            delta = np.abs(chosen - np.asarray(spec['queries']))
            errors.append(float(5 * np.minimum(delta, 72 - delta).mean()))
        family_mae[name] = np.asarray(errors, dtype=np.float64)
    viewpoint = family_mean_delta(family_mae['frozen'], family_mae['student'], [row['family'] for row in pose_local], np.random.default_rng(0))
    require_close('viewpoint', float(family_mae['frozen'].mean()), json.loads(TEACHER_REPORT.read_text())['viewpoint']['frozen_mae'], tol=1e-4)
    d5_reduction = (published['d5'] - student_d5) / published['d5']
    d90_ratio = student_d90 / published['d90']['mean']
    rank_ratio = student_collapse['normalized_effective_rank'] / published['rank']
    variance_ratio = student_collapse['mean_variance'] / published['variance']
    checks = {
        'd5': bool(d5_reduction >= 0.05 and d5_delta['ci95'][1] < 0),
        'map': bool(map_delta['point'] >= 0.005 and map_delta['ci95'][0] > 0),
        'category': bool(category_ci['ci95'][0] >= -0.01),
        'viewpoint': bool(viewpoint['ci95'][1] <= 0.5),
        'collapse': bool(0.90 <= d90_ratio <= 1.10 and rank_ratio >= 0.90 and variance_ratio >= 0.90),
    }
    teacher = json.loads(TEACHER_REPORT.read_text())
    return {
        'frozen_match_min_cosine': min(cosines),
        'd5': {'frozen': published['d5'], 'student': student_d5, 'reduction': d5_reduction, 'difference': d5_delta},
        'map': {'frozen': frozen_map['mAP'], 'student': student_map['mAP'], 'difference': map_delta},
        'recall_at_1': {'frozen': frozen_map['recall_at_1'], 'student': student_map['recall_at_1'], 'difference': recall_delta},
        'category': {'frozen': preserved.macro(flags['frozen'], labels), 'student': preserved.macro(flags['student'], labels),
                     'difference': category_point, 'bootstrap': category_ci},
        'viewpoint': {'frozen': float(family_mae['frozen'].mean()), 'student': float(family_mae['student'].mean()), 'difference': viewpoint},
        'd90': {'frozen': published['d90']['mean'], 'student': student_d90, 'ratio': d90_ratio},
        'rank': {'frozen': published['rank'], 'student': student_collapse['normalized_effective_rank'], 'ratio': rank_ratio},
        'variance': {'frozen': published['variance'], 'student': student_collapse['mean_variance'], 'ratio': variance_ratio},
        'teacher_reused': {'d5': teacher['reused']['frozen_5view']['d5'], 'map': teacher['reused']['frozen_5view']['map'],
                           'category': teacher['category']['teacher_macro'], 'viewpoint_mae': teacher['viewpoint']['teacher_mae']},
        'checks': checks,
        'joint_pass': all(checks.values()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'checkpoints').mkdir(exist_ok=True)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    if not protocol['locked_before_scores']:
        raise SystemExit('the joint rule is not locked')
    if '--eval-only' in sys.argv:
        device = torch.device('cuda:0')
        saved = json.loads((OUT / 'train_state.json').read_text())
        model = BlockStudent().to(device)
        model.load_trainable(torch.load(saved['selected']['path'], map_location='cpu', weights_only=False)['trainable'])
        model.eval()
        started = time.perf_counter()
        result = evaluate(model, device)
        saved['eval_seconds'] = time.perf_counter() - started
        saved['evaluation'] = result
        (OUT / 'report.json').write_text(json.dumps(saved, indent=1))
        print(json.dumps({'eval_seconds': saved['eval_seconds'], 'checks': result['checks'], 'joint_pass': result['joint_pass']}), flush=True)
        return
    ensure_free_bytes(1_000_000_000, "smooth distill student training")
    prep_started = time.perf_counter()
    manifest = load_manifest()
    views = manifest_views(manifest)
    monitor, train_names = split_families(manifest['families'])
    (OUT / 'split.json').write_text(json.dumps({'monitor': monitor, 'train': train_names}, indent=1))
    hold = set(manifest['internal_holdout_families'])
    if set(monitor) & hold or set(train_names) & hold:
        raise SystemExit('the 162-family split overlaps the held-out families')
    records = load_records()
    monitor_set, train_set = set(monitor), set(train_names)
    train_images, train_teacher, train_frozen = load_role(views, train_set, records)
    monitor_images, monitor_teacher, monitor_frozen = load_role(views, monitor_set, records)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    model = BlockStudent().to(device)

    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    matched = unit(uniform_average(encode, train_images[:4]))
    if float((matched * train_teacher[:4]).sum(axis=1).min()) < 0.999:
        raise SystemExit('the cached teacher does not match these training crops')
    initial = encode_monitor(model, monitor_images, device)
    initial_error = relative_error(initial, monitor_teacher, monitor_frozen)
    if abs(initial_error - 1.0) > 1e-3:
        raise SystemExit(f'the initial student is not Frozen on the monitor, relative error {initial_error}')
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(0)
    prep_seconds = time.perf_counter() - prep_started
    print(json.dumps({'prep_seconds': prep_seconds, 'train_images': len(train_images), 'monitor_images': len(monitor_images), 'initial_monitor_relative_error': initial_error}), flush=True)
    trained = train(model, optimizer, rng, train_images, train_teacher, monitor_images, monitor_teacher, monitor_frozen, device)
    del train_images, monitor_images
    selected = trained['selected']
    (OUT / 'train_state.json').write_text(json.dumps({
        'prep_seconds': prep_seconds,
        'train_seconds': trained['seconds'],
        'train_images': len(train_teacher),
        'monitor_images': len(monitor_teacher),
        'epochs': trained['epochs'],
        'updates': trained['updates'],
        'steps_per_epoch': trained['steps_per_epoch'],
        'speed': trained['speed'],
        'time_stop': trained['time_stop'],
        'initial_monitor_relative_error': initial_error,
        'candidates': trained['scored'],
        'selected': selected,
        'student_failure_judgment': 'unchanged',
        'scope': 'one seed development experiment',
    }, indent=1))
    model.load_trainable(torch.load(selected['path'], map_location='cpu', weights_only=False)['trainable'])
    model.eval()
    eval_started = time.perf_counter()
    result = evaluate(model, device)
    eval_seconds = time.perf_counter() - eval_started
    payload = {
        'prep_seconds': prep_seconds,
        'train_seconds': trained['seconds'],
        'eval_seconds': eval_seconds,
        'train_images': len(train_teacher),
        'monitor_images': len(monitor_teacher),
        'epochs': trained['epochs'],
        'updates': trained['updates'],
        'steps_per_epoch': trained['steps_per_epoch'],
        'speed': trained['speed'],
        'time_stop': trained['time_stop'],
        'initial_monitor_relative_error': initial_error,
        'candidates': trained['scored'],
        'selected': selected,
        'evaluation': result,
        'student_failure_judgment': 'unchanged',
        'scope': 'one seed development experiment',
    }
    (OUT / 'report.json').write_text(json.dumps(payload, indent=1))
    print(json.dumps({'selected': selected, 'checks': result['checks'], 'joint_pass': result['joint_pass'],
                      'prep_seconds': prep_seconds, 'train_seconds': trained['seconds'], 'eval_seconds': eval_seconds}), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
