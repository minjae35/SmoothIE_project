"""Prototype, nearest-family and linear category readouts. Does not train an encoder."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path('/workspace/SmoothIE_project')
spec = importlib.util.spec_from_file_location(
    'dreamsim_align_probe', ROOT / 'scripts/analysis/temporal_toybox/dreamsim_align.py')
align = importlib.util.module_from_spec(spec)
spec.loader.exec_module(align)
from eval_smooth_representation_main import family_flags

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/dreamsim_align'
LOCK = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())


def unit(values):
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def macro(correct, labels):
    labels = np.asarray(labels)
    return float(np.mean([correct[labels == group].mean() for group in np.unique(labels)]))


def readout(values):
    fit = unit(np.stack([np.asarray(values[idx], dtype=np.float64).mean(0) for idx in LOCK['fit_indices']]))
    query = np.asarray(values[np.array(LOCK['cat_indices'])], dtype=np.float64)
    labels = np.array([row['product_type'] for row in LOCK['cat']])
    if query.shape[:2] != (len(labels), 4):
        raise SystemExit(f'query shape {query.shape} is not one object by four views')
    flags = family_flags(labels, np.array(LOCK['fit_labels']), fit, query)
    objects = unit(query.mean(1))
    classifier = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
    classifier.fit(fit, np.array(LOCK['fit_labels']))
    if int(np.max(classifier.n_iter_)) >= 1000:
        raise SystemExit('linear probe did not converge')
    correct = (classifier.predict(objects) == labels).astype(float)
    views, view_labels = [], []
    for indexes, label in zip(LOCK['fit_indices'], LOCK['fit_labels']):
        rows = np.asarray(values[list(indexes)], dtype=np.float64)
        views.append(rows)
        view_labels.append(np.full(len(rows), label))
    view_classifier = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
    view_classifier.fit(np.concatenate(views), np.concatenate(view_labels))
    if int(np.max(view_classifier.n_iter_)) >= 1000:
        raise SystemExit('view linear probe did not converge')
    view_pred = view_classifier.predict(query.reshape(-1, query.shape[-1])).reshape(len(labels), 4)
    view_correct = np.array([float(np.mean(row == label) > 0.5) for row, label in zip(view_pred, labels)])
    nearest = flags['nearest'].astype(float)
    return dict(prototype_macro=macro(flags['category'], labels), nearest_object_macro=macro(nearest, labels),
                linear_object_macro=macro(correct, labels), linear_view_macro=macro(view_correct, labels),
                linear_correct=correct.tolist(), linear_view_correct=view_correct.tolist(), nearest_correct=nearest.tolist())


def bootstrap(left, right, labels):
    labels = np.asarray(labels)
    groups = {group: np.flatnonzero(labels == group) for group in np.unique(labels)}
    names = list(groups)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(10000):
        chosen = [groups[names[index]][rng.integers(0, len(groups[names[index]]))] for index in rng.integers(0, len(names), len(names))]
        draws.append(float(np.mean(left[chosen] - right[chosen])))
    draws = np.asarray(draws)
    return dict(mean=float((left - right).mean()), ci95=[float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))])


def encode(model, rgb, mask, needed):
    order = np.array(sorted(needed))
    found = {}
    for start in range(0, len(order), 32):
        index = order[start:start + 32]
        valid = torch.from_numpy(np.asarray(mask[index]).copy()).cuda()
        encoded = align.features(model, torch.from_numpy(np.asarray(rgb[index]).copy()).cuda(), valid)
        for key, value in zip(index, encoded):
            found[int(key)] = value
        if start % 6400 == 0:
            print(f'encoded {start}/{len(order)}', flush=True)
    return found


def main():
    import dev_eval
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    frozen_bank = np.load(align.PRIOR / 'frozen_pooled.npy', mmap_mode='r')
    fit_ids = set(LOCK['fit_ids'])
    cat_ids = {row['family'] for row in LOCK['cat']}
    if fit_ids & cat_ids:
        raise SystemExit('fit and category query objects overlap')
    needed = {int(index) for row in LOCK['fit_indices'] for index in row}
    needed |= {int(index) for row in LOCK['cat_indices'] for index in row}
    frozen = readout(frozen_bank)
    if abs(frozen['prototype_macro'] - align.FROZEN_CATEGORY) > 1e-6:
        raise SystemExit(f"frozen prototype changed: {frozen['prototype_macro']}")
    model = align.load_aligned()
    encoded = encode(model, rgb, mask, needed)
    width = frozen_bank.shape[1]
    aligned_bank = np.zeros((len(rgb), width), dtype=np.float32)
    for key, value in encoded.items():
        aligned_bank[key] = value
    aligned = readout(aligned_bank)
    if abs(aligned['prototype_macro'] - 0.6688725490196079) > 1e-6:
        raise SystemExit(f"aligned prototype changed: {aligned['prototype_macro']}")
    labels = np.array([row['product_type'] for row in LOCK['cat']])
    report = dict(
        published_category_was='prototype cosine, macro over categories. Nearest neighbor was computed by the same function but not used for the decision. No linear probe was used.',
        object_split=dict(fit_objects=len(fit_ids), eval_objects=len(cat_ids), overlap=0),
        frozen=frozen,
        aligned=aligned,
        aligned_minus_frozen=dict(
            prototype_macro=aligned['prototype_macro'] - frozen['prototype_macro'],
            nearest_object_macro=aligned['nearest_object_macro'] - frozen['nearest_object_macro'],
            linear_object_macro=aligned['linear_object_macro'] - frozen['linear_object_macro'],
            linear_view_macro=aligned['linear_view_macro'] - frozen['linear_view_macro'],
            linear_category_bootstrap=bootstrap(np.array(aligned['linear_correct']), np.array(frozen['linear_correct']), labels),
            linear_view_bootstrap=bootstrap(np.array(aligned['linear_view_correct']), np.array(frozen['linear_view_correct']), labels),
            nearest_category_bootstrap=bootstrap(np.array(aligned['nearest_correct']), np.array(frozen['nearest_correct']), labels),
        ),
        failure_verdict_unchanged=True,
    )
    for row in (report['frozen'], report['aligned']):
        row.pop('linear_correct')
        row.pop('linear_view_correct')
        row.pop('nearest_correct')
    (OUT / 'category_probe.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
