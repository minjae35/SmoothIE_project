"""Continuous-frame recognition stability. The protocol hash is checked before any score."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [
    str(ROOT / 'src'),
    str(ROOT / 'scripts'),
    str(ROOT / 'scripts/analysis/selective_seed0'),
    str(ROOT / 'scripts/analysis/temporal_toybox'),
]
from smoothie.models.smoothie import normalize_uint8
from surface import Model, pooled
import query_shift

OUT = ROOT / 'outputs/smoothie_analysis/continuous_recognition_stability'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
RGB = Path('/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache/real_rgb.npy')
MASK = Path('/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache/real_valid.npy')
NAMES = ('frozen', 'control', 'smooth', 'nonlocal')
CHECKPOINTS = {
    'control': PRIOR / 'control/checkpoint.pt',
    'smooth': PRIOR / 'smooth/checkpoint.pt',
    'nonlocal': PRIOR / 'matched/weak_nonlocal/checkpoint.pt',
}


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    protocol = json.loads(blob)
    if protocol['status'] != 'locked_before_scores':
        raise SystemExit('protocol is not the pre-score lock')
    return protocol


def unit(values):
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def write(path, payload):
    path.write_text(json.dumps(payload, indent=1, allow_nan=False))


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    value = spearmanr(x, y).statistic
    if value is None or not np.isfinite(value):
        return None
    return float(value)


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        for name in NAMES:
            path = CHECKPOINTS.get(name)
            if path is not None:
                state = torch.load(path, map_location='cpu', weights_only=False)
                if state['step'] != 4000 or state['seed'] != 0:
                    raise SystemExit(f'{name} is not the locked 4000-step seed-0 run')
                self.model.net.load_lora_state(state['model'])
            self.tails[name] = copy.deepcopy(self.model.bb.blocks[8:])

    def features(self, rgb, names=NAMES):
        backbone = self.model.bb
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = backbone.prepare_tokens_with_masks(normalize_uint8(rgb.permute(0, 3, 1, 2), 'cuda'))
            for block in backbone.blocks[:8]:
                hidden = block(hidden)
        out = {}
        for name in names:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                tokens = hidden
                for block in self.tails[name]:
                    tokens = block(tokens)
                patches = torch.nn.functional.normalize(backbone.norm(tokens)[:, 1:].float(), dim=-1)
            out[name] = patches
        return out


def encode_toybox(heads):
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    queries = [row for row in data['rows'] if row['role'] == 'query']
    if len(queries) != 72:
        raise SystemExit(f'expected the opened 72 queries, found {len(queries)}')
    names = []
    for row in data['rows']:
        names.extend(row['rxplus'])
        if row['role'] == 'query':
            names.extend(row['ryplus'])
            names.extend(row['series'])
    unique = list(dict.fromkeys(names))
    files = [cache / Path(name).name for name in unique]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise SystemExit(f'missing Toybox frames, first {missing[0]}')
    encoded = {name: [] for name in NAMES}
    for start in range(0, len(files), 32):
        images = []
        for path in files[start:start + 32]:
            with Image.open(path) as image:
                images.append(np.asarray(image.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        got = heads.features(torch.from_numpy(np.stack(images)).cuda())
        mask = torch.ones(len(images), 24, 24, device='cuda')
        for name in NAMES:
            encoded[name].append(pooled(got[name], mask).detach().cpu().numpy())
    banks = {name: dict(zip(unique, np.concatenate(encoded[name]), strict=True)) for name in NAMES}
    return queries, banks


def encode_abo(heads):
    rgb = np.load(RGB, mmap_mode='r')
    mask = np.load(MASK, mmap_mode='r')
    count = 73210
    if len(rgb) < count:
        raise SystemExit('ABO cache is shorter than the development block')
    path = OUT / 'weak_nonlocal_abo.npy'
    if path.exists():
        stored = np.load(path, mmap_mode='r')
        if stored.shape == (count, 768) and np.isfinite(stored[-1]).all():
            return np.array(stored)
    bank = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(count, 768))
    for start in range(0, count, 32):
        stop = min(start + 32, count)
        images = torch.from_numpy(np.asarray(rgb[start:stop]).copy()).cuda()
        valid = torch.from_numpy(np.asarray(mask[start:stop]).copy()).cuda()
        got = heads.features(images, ('nonlocal',))
        bank[start:stop] = pooled(got['nonlocal'], valid).detach().cpu().numpy()
        if start % 2048 == 0:
            print(json.dumps({'encoded_abo': stop, 'total': count}), flush=True)
    bank.flush()
    return np.array(bank)


def top_decision(query, gallery, gallery_ids, truth, tie):
    query = unit(query)
    gallery = unit(gallery)
    scores = query @ gallery.T
    top = scores.max(axis=1)
    near = scores >= top[:, None] - tie
    ids = np.asarray(gallery_ids)
    correct = np.empty(len(query), dtype=bool)
    predicted = []
    for index in range(len(query)):
        chosen = ids[near[index]]
        correct[index] = bool(chosen.size and np.all(chosen == truth))
        predicted.append(tuple(sorted(set(chosen.tolist()))))
    return correct, predicted


def linear_pairs(correct, predicted, closed):
    if closed:
        nxt_c = np.roll(correct, -1)
        nxt_p = predicted[1:] + predicted[:1]
    else:
        nxt_c = correct[1:]
        correct = correct[:-1]
        nxt_p = predicted[1:]
        predicted = predicted[:-1]
    return correct, nxt_c, predicted, nxt_p


def object_row(correct, predicted, features, closed):
    features = unit(features)
    if closed:
        distance = 1 - np.sum(features * np.roll(features, -1, axis=0), axis=1)
    else:
        distance = 1 - np.sum(features[1:] * features[:-1], axis=1)
    start, nxt, pred, nxt_pred = linear_pairs(correct, predicted, closed)
    eligible = np.asarray(start, dtype=bool)
    changed = np.array([left != right for left, right in zip(pred, nxt_pred)], dtype=bool)
    both = eligible & np.asarray(nxt, dtype=bool)
    lost = float((~np.asarray(nxt, dtype=bool))[eligible].mean()) if eligible.any() else None
    return dict(
        accuracy=float(np.asarray(correct).mean()),
        flip=float(changed.mean()),
        correct_to_wrong=lost,
        both_correct=float(both.mean()),
        all_correct=bool(correct.all()),
        distance=float(distance.mean()),
        start_correct=start,
        next_wrong=~nxt,
    )


def rates(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return values


def grouped(rows, key, group):
    buckets = {}
    for row in rows:
        if row[key] is None:
            continue
        buckets.setdefault(row[group], []).append(row[key])
    return {name: np.asarray(values, dtype=np.float64) for name, values in buckets.items()}


def point_from_groups(groups):
    if not groups:
        return None
    return float(np.mean([values.mean() for values in groups.values()]))


def bootstrap_groups(groups, seed, draws):
    if not groups:
        return dict(delta=None, ci95=[None, None], n=0, groups=0)
    names = sorted(groups)
    point = point_from_groups(groups)
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        chosen = rng.integers(0, len(names), size=len(names))
        parts = []
        for pick in chosen:
            pool = groups[names[pick]]
            parts.append(pool[rng.integers(0, len(pool), size=len(pool))].mean())
        samples[index] = np.mean(parts)
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(delta=point, ci95=[float(low), float(high)], n=int(sum(len(v) for v in groups.values())), groups=len(names))


def paired_groups(left, right, group):
    buckets = {}
    index = {row['id']: row for row in right}
    for row in left:
        other = index[row['id']]
        if row['correct_to_wrong'] is None or other['correct_to_wrong'] is None:
            continue
        buckets.setdefault(row[group], []).append(row['correct_to_wrong'] - other['correct_to_wrong'])
    return {name: np.asarray(values, dtype=np.float64) for name, values in buckets.items()}


def object_groups(rows, key, group):
    return grouped(rows, key, group)


def flat_bootstrap(values, seed, draws):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return dict(delta=None, ci95=[None, None], n=0)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(delta=float(values.mean()), ci95=[float(low), float(high)], n=int(len(values)))


def resample_pairs(xs, ys, labels, mode, seed, draws):
    rng = np.random.default_rng(seed)
    samples = []
    skipped = 0
    if mode == 'object':
        xs = np.asarray(xs)
        ys = np.asarray(ys)
        for _ in range(draws):
            pick = rng.integers(0, len(xs), size=len(xs))
            value = spearman(xs[pick], ys[pick])
            if value is None:
                skipped += 1
            else:
                samples.append(value)
    else:
        order = {}
        for index, label in enumerate(labels):
            order.setdefault(label, []).append(index)
        names = sorted(order)
        xs = np.asarray(xs)
        ys = np.asarray(ys)
        for _ in range(draws):
            chosen = []
            for pick in rng.integers(0, len(names), size=len(names)):
                pool = np.asarray(order[names[pick]])
                chosen.extend(pool[rng.integers(0, len(pool), size=len(pool))].tolist())
            value = spearman(xs[chosen], ys[chosen])
            if value is None:
                skipped += 1
            else:
                samples.append(value)
    if not samples or skipped > 0.2 * draws:
        return dict(correlation=spearman(xs, ys) if mode == 'object' else spearman(np.asarray(xs), np.asarray(ys)), ci95=[None, None], undefined_draws=skipped)
    low, high = np.quantile(np.asarray(samples), [0.025, 0.975])
    point = spearman(np.asarray(xs), np.asarray(ys))
    return dict(correlation=point, ci95=[float(low), float(high)], undefined_draws=skipped)


def pose_mae(rows, features):
    catalog = json.loads((ROOT / 'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    present = {row['spin_id']: set(row['passed']) for row in catalog}
    errors = []
    count = 0
    z = unit(features)
    for index, row in enumerate(rows):
        ok = present[row['spin_id']]
        gallery = [angle for angle in range(0, 72, 6) if angle in ok]
        queries = [angle for angle in range(0, 72, 2) if angle % 6 and angle in ok and angle - angle % 6 in gallery and (angle - angle % 6 + 6) % 72 in gallery]
        chosen = np.array(gallery)[(z[index, queries] @ z[index, gallery].T).argmax(1)]
        delta = np.abs(chosen - np.array(queries))
        errors.append(float(5 * np.minimum(delta, 72 - delta).mean()))
        count += len(queries)
    if count != 1145:
        raise SystemExit(f'pose query count {count} != 1145')
    return float(np.mean(errors))


def toybox_objects(queries, banks, tie):
    rows = {name: [] for name in NAMES}
    frame_correct = {name: [] for name in NAMES}
    for row in sorted(queries, key=lambda item: (item['category'], item['id'])):
        peers = [item for item in queries if item['category'] == row['category']]
        gallery_keys = [key for item in peers for key in item['rxplus']]
        gallery_ids = [item['category'] + '/' + item['id'] for item in peers for _ in item['rxplus']]
        truth = row['category'] + '/' + row['id']
        series = sorted(row['series'], key=lambda name: int(Path(name).stem.rsplit('_', 1)[1]))
        if len(series) != 7:
            raise SystemExit(f'{truth} does not have seven successive frames')
        numbers = [int(Path(name).stem.rsplit('_', 1)[1]) for name in series]
        if numbers != list(range(numbers[0], numbers[0] + 7)):
            raise SystemExit(f'{truth} frames are not successive')
        for name in NAMES:
            sequence = np.stack([banks[name][key] for key in series])
            gallery = np.stack([banks[name][key] for key in gallery_keys])
            correct, predicted = top_decision(sequence, gallery, gallery_ids, truth, tie)
            packed = object_row(correct, predicted, sequence, False)
            packed.update(id=truth, category=row['category'])
            rows[name].append({key: value for key, value in packed.items() if key not in ('start_correct', 'next_wrong')})
            frame_correct[name].append(correct)
    return rows, frame_correct


def summarize_reader(rows, frame_correct, group, mode, protocol, closed_common):
    bars = protocol['bars']
    seed, draws = bars['seed'], bars['bootstrap']
    summary = {}
    for name in NAMES:
        own = rows[name]
        summary[name] = dict(
            accuracy=point_from_groups(object_groups(own, 'accuracy', group)) if mode == 'group' else float(np.mean([row['accuracy'] for row in own])),
            flip=point_from_groups(object_groups(own, 'flip', group)) if mode == 'group' else float(np.mean([row['flip'] for row in own])),
            correct_to_wrong=point_from_groups(object_groups(own, 'correct_to_wrong', group)) if mode == 'group' else flat_bootstrap([row['correct_to_wrong'] for row in own if row['correct_to_wrong'] is not None], seed, draws)['delta'],
            maintain_all=float(np.mean([row['all_correct'] for row in own])),
            maintain_pairs=float(np.mean([row['both_correct'] for row in own])),
            distance=float(np.mean([row['distance'] for row in own])),
            n=len(own),
            n_correct_to_wrong=sum(row['correct_to_wrong'] is not None for row in own),
        )
    def pack_contrast(field, left_name, right_name):
        if mode == 'object':
            left = {row['id']: row[field] for row in rows[left_name]}
            values = []
            for row in rows[right_name]:
                if left[row['id']] is None or row[field] is None:
                    continue
                values.append(float(left[row['id']]) - float(row[field]))
            return flat_bootstrap(values, seed, draws)
        buckets = {}
        index = {row['id']: row for row in rows[right_name]}
        for row in rows[left_name]:
            if row[field] is None or index[row['id']][field] is None:
                continue
            buckets.setdefault(row[group], []).append(float(row[field]) - float(index[row['id']][field]))
        groups = {name: np.asarray(values, dtype=np.float64) for name, values in buckets.items()}
        return bootstrap_groups(groups, seed, draws)
    contrasts = {}
    fields = dict(accuracy='accuracy', flip='flip', correct_to_wrong='correct_to_wrong', maintain_all='all_correct', maintain_pairs='both_correct', distance='distance')
    for key, field in fields.items():
        contrasts[key] = dict(
            smooth_minus_control=pack_contrast(field, 'smooth', 'control'),
            smooth_minus_nonlocal=pack_contrast(field, 'smooth', 'nonlocal'),
            smooth_minus_frozen=pack_contrast(field, 'smooth', 'frozen'),
        )
    common = common_rates(rows, frame_correct, group, mode, seed, draws, closed_common)
    relation = relations(rows, group, mode, seed, draws)
    rates_c2w = [summary[name]['correct_to_wrong'] for name in NAMES]
    saturated = all(value is not None and value < bars['saturation_correct_to_wrong'] for value in rates_c2w)
    kept = summary['smooth']['accuracy'] is not None and summary['smooth']['accuracy'] >= bars['accurate_floor'] and summary['smooth']['accuracy'] >= summary['frozen']['accuracy'] - bars['accuracy_tolerance']
    reduced = clears(contrasts['correct_to_wrong']['smooth_minus_control']) and clears(contrasts['correct_to_wrong']['smooth_minus_nonlocal'])
    return dict(models=summary, contrasts=contrasts, common_correct_to_wrong=common, relationship=relation,
                saturated=bool(saturated), recognition_kept=bool(kept), instability_reduced=bool(reduced and not saturated),
                supports_development=bool((not saturated) and kept and reduced))


def clears(row):
    return row['delta'] is not None and row['delta'] < 0 and row['ci95'][1] is not None and row['ci95'][1] < 0


def common_rates(rows, frame_correct, group, mode, seed, draws, closed):
    stack = np.stack([np.stack(frame_correct[name]) for name in NAMES])
    shared = stack.all(axis=0)
    per = {name: [] for name in NAMES}
    for object_index, row in enumerate(rows['frozen']):
        start = shared[object_index]
        if closed:
            eligible = start
            nxt = np.roll(stack[:, object_index], -1, axis=1)
        else:
            eligible = start[:-1]
            nxt = stack[:, object_index, 1:]
        for model_index, name in enumerate(NAMES):
            rate = None if not eligible.any() else float((eligible & ~nxt[model_index]).sum() / eligible.sum())
            per[name].append(dict(id=row['id'], category=row.get('category', row['id']), correct_to_wrong=rate))
    if mode == 'object':
        out = {}
        for name in NAMES:
            values = [row['correct_to_wrong'] for row in per[name] if row['correct_to_wrong'] is not None]
            out[name] = flat_bootstrap(values, seed, draws)
        left = {row['id']: row['correct_to_wrong'] for row in per['smooth']}
        out['smooth_minus_control'] = flat_bootstrap([left[row['id']] - row['correct_to_wrong'] for row in per['control'] if left[row['id']] is not None and row['correct_to_wrong'] is not None], seed, draws)
        out['smooth_minus_nonlocal'] = flat_bootstrap([left[row['id']] - row['correct_to_wrong'] for row in per['nonlocal'] if left[row['id']] is not None and row['correct_to_wrong'] is not None], seed, draws)
        return out
    out = {}
    for name in NAMES:
        out[name] = bootstrap_groups(grouped(per[name], 'correct_to_wrong', 'category'), seed, draws)
    out['smooth_minus_control'] = bootstrap_groups(paired_groups(per['smooth'], per['control'], 'category'), seed, draws)
    out['smooth_minus_nonlocal'] = bootstrap_groups(paired_groups(per['smooth'], per['nonlocal'], 'category'), seed, draws)
    return out


def relations(rows, group, mode, seed, draws):
    out = {}
    labels = [row[group] if mode != 'object' else row['id'] for row in rows['frozen']]
    resample = 'object' if mode == 'object' else 'group'
    for name in NAMES:
        xs, ys, used = [], [], []
        for row in rows[name]:
            if row['correct_to_wrong'] is None:
                continue
            xs.append(row['distance'])
            ys.append(row['correct_to_wrong'])
            used.append(row[group] if mode != 'object' else row['id'])
        out[name] = resample_pairs(xs, ys, used, 'object' if mode == 'object' else 'group', seed, draws)
    dx, dy, used = [], [], []
    index = {row['id']: row for row in rows['control']}
    for row in rows['smooth']:
        other = index[row['id']]
        dx.append(row['distance'] - other['distance'])
        dy.append(row['flip'] - other['flip'])
        used.append(row[group] if mode != 'object' else row['id'])
    out['smooth_minus_control_distance_vs_flip'] = resample_pairs(dx, dy, used, resample, seed, draws)
    return out


def category_macro(rows):
    groups = object_groups(rows, 'accuracy', 'category')
    return point_from_groups(groups)


def overwrite_category_accuracy(block, rows, protocol):
    """Decision accuracy for the category reader is the product-type macro."""
    bars = protocol['bars']
    seed, draws = bars['seed'], bars['bootstrap']
    for name in NAMES:
        block['models'][name]['accuracy'] = category_macro(rows[name])
        for key, field in (('flip', 'flip'), ('correct_to_wrong', 'correct_to_wrong'), ('maintain_pairs', 'both_correct')):
            block['models'][name][key] = point_from_groups(object_groups(rows[name], field, 'category'))
        block['models'][name]['maintain_all'] = point_from_groups(object_groups(
            [dict(row, all_correct=float(row['all_correct'])) for row in rows[name]], 'all_correct', 'category'))
        block['models'][name]['distance'] = point_from_groups(object_groups(rows[name], 'distance', 'category'))
    # Contrasts were object-grouped by product type already when group='category'.
    # Recompute the kept and saturated flags from the macro rates.
    rates_c2w = [block['models'][name]['correct_to_wrong'] for name in NAMES]
    saturated = all(value is not None and value < bars['saturation_correct_to_wrong'] for value in rates_c2w)
    smooth = block['models']['smooth']['accuracy']
    frozen = block['models']['frozen']['accuracy']
    kept = smooth is not None and smooth >= bars['accurate_floor'] and smooth >= frozen - bars['accuracy_tolerance']
    reduced = clears(block['contrasts']['correct_to_wrong']['smooth_minus_control']) and clears(block['contrasts']['correct_to_wrong']['smooth_minus_nonlocal'])
    block['saturated'] = bool(saturated)
    block['recognition_kept'] = bool(kept)
    block['instability_reduced'] = bool(reduced and not saturated)
    block['supports_development'] = bool((not saturated) and kept and reduced)
    block['bootstrap_checked'] = dict(seed=seed, draws=draws)
    return block


def abo_identity(features, lock, tie):
    indices = np.array(lock['pose_indices'])
    gallery = list(range(0, 72, 6))
    rows = {name: [] for name in NAMES}
    frame_correct = {name: [] for name in NAMES}
    packed_check = {}
    for name in NAMES:
        z = unit(np.asarray(features[name][indices], dtype=np.float64))
        correct, margin = query_shift.decisions(z, gallery)
        packed_check[name] = query_shift.pack(correct, margin, z)
        scores = np.einsum('ovd,tgd->ovtg', z, z[:, gallery])
        best = scores.max(axis=3)
        top = best.max(axis=2)
        near = best >= top[:, :, None] - tie
        for index, meta in enumerate(lock['pose_rows']):
            predicted = [tuple(sorted(int(item) for item in np.flatnonzero(near[index, view]))) for view in range(z.shape[1])]
            packed = object_row(correct[index], predicted, z[index], True)
            packed.update(id=meta['spin_id'], category=meta['spin_id'])
            rows[name].append({key: value for key, value in packed.items() if key not in ('start_correct', 'next_wrong')})
            frame_correct[name].append(np.asarray(correct[index], dtype=bool))
    return rows, frame_correct, packed_check


def fit_category(features, lock):
    labels = {row['family']: row['product_type'] for row in lock['cat']}
    rows = {name: [] for name in NAMES}
    frame_correct = {name: [] for name in NAMES}
    iterations = {}
    for name in NAMES:
        values = features[name]
        xs, ys = [], []
        for indexes, label in zip(lock['fit_indices'], lock['fit_labels']):
            xs.append(np.asarray(values[list(indexes)], dtype=np.float64))
            ys.append(np.full(len(indexes), label))
        classifier = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
        classifier.fit(np.concatenate(xs), np.concatenate(ys))
        iterations[name] = int(np.max(classifier.n_iter_))
        if iterations[name] >= 1000:
            return None, iterations
        for indexes, meta in zip(lock['pose_indices'], lock['pose_rows']):
            if meta['family'] not in labels:
                continue
            truth = labels[meta['family']]
            views = np.asarray(values[list(indexes)], dtype=np.float64)
            predicted_labels = classifier.predict(views).tolist()
            correct = np.array([label == truth for label in predicted_labels])
            predicted = [(label,) for label in predicted_labels]
            packed = object_row(correct, predicted, views, True)
            packed.update(id=meta['spin_id'], category=truth)
            rows[name].append({key: value for key, value in packed.items() if key not in ('start_correct', 'next_wrong')})
            frame_correct[name].append(correct)
    return (rows, frame_correct), iterations


def main():
    protocol = locked()
    bars = protocol['bars']
    anchors = protocol['published_anchors']
    print(json.dumps({'protocol': (OUT / 'protocol.sha256').read_text().strip()}), flush=True)
    heads = Heads()
    with torch.inference_mode():
        queries, banks = encode_toybox(heads)
    distances = {}
    for name in NAMES:
        per = []
        for row in queries:
            series = sorted(row['series'], key=lambda item: int(Path(item).stem.rsplit('_', 1)[1]))
            seq = unit(np.stack([banks[name][key] for key in series]))
            per.append(float((1 - np.sum(seq[1:] * seq[:-1], axis=1)).mean()))
        distances[name] = float(np.mean(per))
    distance_error = {name: abs(distances[name] - anchors['toybox_distance_mean'][name]) for name in NAMES}
    if any(error > bars['distance_atol'] for error in distance_error.values()):
        write(OUT / 'gate_failure.json', dict(gate='toybox_distance', got=distances, error=distance_error))
        raise SystemExit(f'toybox distance gate failed {distance_error}')
    lock = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
    saved = {
        'frozen': np.load(PRIOR / 'frozen_pooled.npy', mmap_mode='r'),
        'control': np.load(PRIOR / 'control_pooled.npy', mmap_mode='r'),
        'smooth': np.load(PRIOR / 'smooth_pooled.npy', mmap_mode='r'),
    }
    identity_rows, identity_frames, packed = {}, {}, {}
    # Gate the three saved models before spending the nonlocal encode.
    partial = {name: saved[name] for name in ('frozen', 'control', 'smooth')}
    # query_shift.pack needs all three; nonlocal is checked after encoding.
    published = json.loads((PRIOR / 'query_shift.json').read_text())
    for name in ('frozen', 'control', 'smooth'):
        z = unit(np.asarray(saved[name][np.array(lock['pose_indices'])], dtype=np.float64))
        correct, margin = query_shift.decisions(z, list(range(0, 72, 6)))
        got = query_shift.pack(correct, margin, z)
        for key, value in published[name].items():
            if isinstance(value, float) and abs(got[key] - value) > 1e-12:
                write(OUT / 'gate_failure.json', dict(gate='query_shift', model=name, key=key, got=got[key], published=value))
                raise SystemExit(f'query_shift drifted for {name} {key}')
    development = json.loads((PRIOR / 'development.json').read_text())
    matched = json.loads((PRIOR / 'matched/results.json').read_text())
    prototype = {
        'frozen': development['frozen']['macro_category'],
        'control': development['control']['macro_category'],
        'smooth': development['smooth']['macro_category'],
        'nonlocal': matched['summary']['weak_nonlocal']['abo']['macro_category'],
    }
    if any(abs(prototype[name] - anchors['prototype_category'][name]) > 1e-12 for name in NAMES):
        raise SystemExit(f'prototype category drifted {prototype}')
    with torch.inference_mode():
        nonlocal_abo = encode_abo(heads)
    features = dict(saved)
    features['nonlocal'] = nonlocal_abo
    pose = {}
    for name in NAMES:
        pose[name] = pose_mae(lock['pose_rows'], np.asarray(features[name][np.array(lock['pose_indices'])], dtype=np.float64))
    pose_error = {name: abs(pose[name] - anchors['pose_mae'][name]) for name in NAMES}
    if any(error > bars['pose_atol'] for error in pose_error.values()):
        write(OUT / 'gate_failure.json', dict(gate='pose', got=pose, error=pose_error))
        raise SystemExit(f'pose gate failed {pose_error}')
    toy_rows, toy_frames = toybox_objects(queries, banks, bars['tie'])
    toy = summarize_reader(toy_rows, toy_frames, 'category', 'group', protocol, False)
    identity_rows, identity_frames, packed = abo_identity(features, lock, bars['tie'])
    for name in ('frozen', 'control', 'smooth'):
        for key, value in published[name].items():
            if isinstance(value, float) and abs(packed[name][key] - value) > 1e-12:
                raise SystemExit(f'packed identity drifted for {name} {key}')
    abo = summarize_reader(identity_rows, identity_frames, 'category', 'object', protocol, True)
    fitted, iterations = fit_category(features, lock)
    if fitted is None:
        category = dict(status='not_converged', n_iter=iterations, supports_development=False)
    else:
        category_rows, category_frames = fitted
        category = summarize_reader(category_rows, category_frames, 'category', 'group', protocol, True)
        category = overwrite_category_accuracy(category, category_rows, protocol)
        category['n_iter'] = iterations
        category['status'] = 'ok'
        category['excluded_spins'] = ['e7e16e4e', '2889a269']
    preservation = dict(
        prototype_category=prototype,
        prototype_gap_smooth=float(anchors['prototype_category']['frozen'] - prototype['smooth']),
        prototype_ok=bool(prototype['smooth'] >= anchors['prototype_category']['frozen'] - bars['prototype_tolerance']),
        pose_mae=pose,
        pose_gap_smooth=float(pose['smooth'] - pose['frozen']),
        pose_ok=bool(pose['smooth'] - pose['frozen'] <= bars['pose_tolerance_deg']),
    )
    preservation['ok'] = bool(preservation['prototype_ok'] and preservation['pose_ok'])
    supports = [name for name, block in (('toybox_identity', toy), ('abo_identity', abo), ('abo_category', category)) if block.get('supports_development')]
    report = dict(
        role=protocol['role'],
        protocol_sha256=(OUT / 'protocol.sha256').read_text().strip(),
        reproduction=dict(toybox_distance=distances, query_shift_matched=True, pose_mae=pose, prototype_category=prototype),
        reused=dict(
            toybox_map=json.loads((PRIOR / 'toybox.json').read_text())['summary']['map'],
            toybox_jerk=json.loads((PRIOR / 'toybox.json').read_text())['summary']['jerk'],
            abo_identity_published={name: published[name] for name in ('frozen', 'control', 'smooth')},
            note='CORe50 recognition stability was already reported and is not repeated. ALOI was not opened.',
        ),
        toybox_identity=strip_objects(toy, toy_rows),
        abo_identity=strip_objects(abo, identity_rows),
        abo_category=category if fitted is None else strip_objects(category, category_rows),
        preservation=preservation,
        develop=bool(preservation['ok'] and len(supports) > 0),
        supporting_readers=supports,
    )
    write(OUT / 'results.json', report)
    print(json.dumps(dict(develop=report['develop'], supporting=supports, saturated=dict(toybox=toy['saturated'], abo_identity=abo['saturated'], abo_category=category.get('saturated'))), indent=1), flush=True)


def strip_objects(block, rows):
    kept = {key: value for key, value in block.items()}
    kept['objects'] = {name: [{k: row[k] for k in ('id', 'category', 'accuracy', 'flip', 'correct_to_wrong', 'both_correct', 'all_correct', 'distance')} for row in rows[name]] for name in NAMES}
    return kept


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
