"""Decompose the Toybox jerk increase and the retrieval margin. No training."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts/analysis/temporal_toybox'), str(ROOT / 'src'),
                str(ROOT / 'scripts/analysis/selective_seed0')]
from evaluate import OUT, Heads, encode_paths
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.metrics.trajectory import log_speed_jerk, window_scores

NAMES = ('frozen', 'control', 'smooth')
ANIMALS = {'cat', 'duck', 'giraffe', 'horse'}
HOUSEHOLD = {'cup', 'mug', 'spoon', 'ball'}
VEHICLE = {'airplane', 'car', 'helicopter', 'truck'}


def group_of(category):
    if category in ANIMALS:
        return 'animal'
    if category in HOUSEHOLD:
        return 'household'
    if category in VEHICLE:
        return 'vehicle'
    raise KeyError(category)


def jerk_from_lengths(lengths):
    return float(np.mean(np.abs(np.diff(np.log(lengths), n=2))))


def window_rows(bank, queries):
    rows = []
    for query in queries:
        seq = np.stack([bank[key] for key in query['series']])
        seq = seq / np.maximum(np.linalg.norm(seq, axis=1, keepdims=True), 1e-12)
        for start in range(3):
            points = seq[start:start + 5]
            lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            scored = window_scores(points)
            rows.append(dict(
                id=query['category'] + '/' + query['id'],
                group=group_of(query['category']),
                lengths=lengths,
                jerk=None if np.any(lengths < 1e-6) else jerk_from_lengths(lengths),
                alpha=None if scored is None else scored['alpha_h'],
                excess=None if scored is None else scored['excess'],
                speed_ratio=None if scored is None else scored['speed_ratio'],
            ))
    return rows


def summarize_windows(per_model):
    frozen, control, smooth = (per_model[name] for name in NAMES)
    scale = np.stack([row['lengths'] for row in smooth]) / np.stack([row['lengths'] for row in control])
    control_len = np.stack([row['lengths'] for row in control])
    order = np.argsort(control_len, axis=1)
    ranked_scale = np.take_along_axis(scale, order, axis=1)
    jerk = {name: np.array([row['jerk'] for row in per_model[name]]) for name in NAMES}
    alpha = {name: np.array([row['alpha'] for row in per_model[name]], dtype=float) for name in NAMES}
    excess = {name: np.array([row['excess'] for row in per_model[name]], dtype=float) for name in NAMES}
    cv = {}
    for name in NAMES:
        lengths = np.stack([row['lengths'] for row in per_model[name]])
        cv[name] = lengths.std(1) / lengths.mean(1)
    log_len = np.log(control_len.ravel())
    log_scale = np.log(scale.ravel())
    slope = float(np.polyfit(log_len, log_scale, 1)[0])
    return dict(
        windows=int(len(frozen)),
        mean_jerk={name: float(jerk[name].mean()) for name in NAMES},
        jerk_up_fraction=float(np.mean(jerk['smooth'] > jerk['control'])),
        mean_alpha={name: float(np.nanmean(alpha[name])) for name in NAMES},
        mean_excess={name: float(np.nanmean(excess[name])) for name in NAMES},
        mean_cv={name: float(cv[name].mean()) for name in NAMES},
        scale_by_control_rank=[float(ranked_scale[:, rank].mean()) for rank in range(4)],
        log_scale_vs_log_control_slope=slope,
        mean_scale=float(scale.mean()),
    )


def retrieval(banks, queries):
    objects = []
    for query in queries:
        peers = [item for item in queries if item['category'] == query['category']]
        gallery_keys = [key for item in peers for key in item['rxplus']]
        ids = [item['id'] for item in peers for _ in item['rxplus']]
        own_keys = query['rxplus']
        other_keys = [key for item in peers if item['id'] != query['id'] for key in item['rxplus']]
        record = dict(id=query['category'] + '/' + query['id'], group=group_of(query['category']))
        for name in NAMES:
            q = np.stack([banks[name][key] for key in query['ryplus']])
            gallery = np.stack([banks[name][key] for key in gallery_keys])
            own = np.stack([banks[name][key] for key in own_keys])
            other = np.stack([banks[name][key] for key in other_keys])
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            own = own / np.maximum(np.linalg.norm(own, axis=1, keepdims=True), 1e-12)
            other = other / np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1e-12)
            pos = (q @ own.T).max(1)
            neg = (q @ other.T).max(1)
            score = retrieval_scores_tie_aware(q, [query['id']] * len(q), gallery, ids)
            record[name] = dict(map=score['mAP'], recall=score['recall_at_1'],
                                pos=float(pos.mean()), neg=float(neg.mean()), margin=float((pos - neg).mean()))
        objects.append(record)
    return objects


def margin_table(objects):
    def pack(rows):
        out = dict(n=len(rows))
        for left, right in (('control', 'frozen'), ('smooth', 'control'), ('smooth', 'frozen')):
            dp = np.array([row[left]['pos'] - row[right]['pos'] for row in rows])
            dn = np.array([row[left]['neg'] - row[right]['neg'] for row in rows])
            dm = np.array([row[left]['margin'] - row[right]['margin'] for row in rows])
            da = np.array([row[left]['map'] - row[right]['map'] for row in rows])
            out[f'{left}_minus_{right}'] = dict(
                d_pos=float(dp.mean()), d_neg=float(dn.mean()), d_margin=float(dm.mean()), d_map=float(da.mean()),
                pos=float(np.mean([row[left]['pos'] for row in rows])),
                neg=float(np.mean([row[left]['neg'] for row in rows])),
                margin=float(np.mean([row[left]['margin'] for row in rows])),
                map=float(np.mean([row[left]['map'] for row in rows])),
                base_pos=float(np.mean([row[right]['pos'] for row in rows])),
                base_neg=float(np.mean([row[right]['neg'] for row in rows])),
                base_margin=float(np.mean([row[right]['margin'] for row in rows])),
                base_map=float(np.mean([row[right]['map'] for row in rows])),
            )
        return out

    frozen_hit = [row for row in objects if row['frozen']['margin'] >= 0]
    frozen_miss = [row for row in objects if row['frozen']['margin'] < 0]
    splits = dict(all=pack(objects), frozen_positive_margin=pack(frozen_hit), frozen_negative_margin=pack(frozen_miss))
    for name in ('animal', 'household', 'vehicle'):
        splits[name] = pack([row for row in objects if row['group'] == name])
    return splits


def core_margins():
    import dev_eval
    lock = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
    core = lock['core']
    start = len(lock['abo'])
    banks = {name: np.load(OUT / f'{name}_pooled.npy', mmap_mode='r')[start:] for name in NAMES}
    gallery = [row for row in core if row['session'] == 2]
    queries = [row for row in core if row['session'] in (4, 6)]
    by_cat = {}
    for index, row in enumerate(gallery):
        by_cat.setdefault(row['category'], []).append(index)
    index_of = {row['frame']: i for i, row in enumerate(core)}
    totals = {name: [] for name in NAMES}
    for row in queries:
        own = [index_of[item['frame']] for item in gallery if item['object_id'] == row['object_id']]
        other = [index_of[item['frame']] for item in gallery
                 if item['category'] == row['category'] and item['object_id'] != row['object_id']]
        q = index_of[row['frame']]
        for name in NAMES:
            vector = banks[name][q]
            vector = vector / max(np.linalg.norm(vector), 1e-12)
            pos = float((banks[name][own] @ vector).max())
            neg = float((banks[name][other] @ vector).max())
            totals[name].append((pos, neg, pos - neg))
    summary = {}
    for name in NAMES:
        values = np.array(totals[name])
        summary[name] = dict(pos=float(values[:, 0].mean()), neg=float(values[:, 1].mean()), margin=float(values[:, 2].mean()),
                             frames=int(len(values)))
    summary['control_minus_frozen'] = dict(
        d_pos=summary['control']['pos'] - summary['frozen']['pos'],
        d_neg=summary['control']['neg'] - summary['frozen']['neg'],
        d_margin=summary['control']['margin'] - summary['frozen']['margin'])
    summary['smooth_minus_control'] = dict(
        d_pos=summary['smooth']['pos'] - summary['control']['pos'],
        d_neg=summary['smooth']['neg'] - summary['control']['neg'],
        d_margin=summary['smooth']['margin'] - summary['control']['margin'])
    return summary


def main():
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    queries = [row for row in data['rows'] if row['role'] == 'query']
    names = []
    for row in queries:
        names.extend(row['rxplus'])
        names.extend(row['ryplus'])
        names.extend(row['series'])
    unique = list(dict.fromkeys(names))
    heads = Heads()
    import torch
    with torch.inference_mode():
        encoded = encode_paths(heads, [cache / Path(name).name for name in unique])
    banks = {name: dict(zip(unique, encoded[name], strict=True)) for name in NAMES}
    windows = {name: window_rows(banks[name], queries) for name in NAMES}
    report = dict(
        series='ryplus consecutive archive frames',
        gallery='same-category query rxplus',
        query='ryplus',
        windows=summarize_windows(windows),
        retrieval=margin_table(retrieval(banks, queries)),
        core50=core_margins(),
    )
    (OUT / 'diagnosis.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(windows=report['windows'], core50=report['core50']), indent=1))


if __name__ == '__main__':
    main()
