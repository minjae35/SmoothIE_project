"""Viewpoint-conditioned readouts for the temporal Toybox models. No training."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts/analysis/temporal_toybox'), str(ROOT / 'src'),
                str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0')]
from evaluate import OUT, Heads, encode_paths

NAMES = ('frozen', 'control', 'smooth')


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def spearman(a, b):
    ar = np.argsort(np.argsort(a))
    br = np.argsort(np.argsort(b))
    if ar.std() == 0 or br.std() == 0:
        return np.nan
    return float(np.corrcoef(ar, br)[0, 1])


def toybox_link():
    per = json.loads((OUT / 'toybox.json').read_text())['objects']
    rows = []
    for index, base in enumerate(per['frozen']):
        row = dict(id=base['id'])
        for name in NAMES:
            item = per[name][index]
            assert item['id'] == base['id']
            row[name] = item
        rows.append(row)
    dist = np.array([row['smooth']['distance'] - row['control']['distance'] for row in rows])
    ap = np.array([row['smooth']['map'] - row['control']['map'] for row in rows])
    return dict(n=len(rows), distance_map_pearson=float(np.corrcoef(dist, ap)[0, 1]),
                distance_map_spearman=spearman(dist, ap),
                mean_distance_drop=float(-dist.mean()), mean_map_gain=float(ap.mean()))


def lag_curve(banks, queries):
    lags = {name: [] for name in NAMES}
    residual = {name: [] for name in NAMES}
    for query in queries:
        for name in NAMES:
            seq = unit(np.stack([banks[name][key] for key in query['series']]))
            for lag in range(1, 7):
                lags[name].append((lag, float((1 - np.sum(seq[:-lag] * seq[lag:], axis=1)).mean())))
            # Interior points against the chord from the first to the last frame.
            chord = seq[-1] - seq[0]
            length = np.linalg.norm(chord)
            direction = chord / max(length, 1e-12)
            miss = []
            for point in seq[1:-1]:
                offset = point - seq[0]
                along = np.dot(offset, direction)
                miss.append(float(np.linalg.norm(offset - along * direction)))
            residual[name].append(float(np.mean(miss)))
    out = {}
    for name in NAMES:
        by_lag = []
        for lag in range(1, 7):
            values = [value for step, value in lags[name] if step == lag]
            by_lag.append(dict(lag=lag, distance=float(np.mean(values))))
        out[name] = dict(by_lag=by_lag, chord_residual=float(np.mean(residual[name])))
    return out


def abo_curves():
    lock = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
    indices = np.array(lock['pose_indices'])
    catalog = json.loads((ROOT / 'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    passed = {row['spin_id']: set(row['passed']) for row in catalog}
    curves = {}
    pose_mae = {}
    identity = {}
    for name in NAMES:
        bank = np.load(OUT / f'{name}_pooled.npy', mmap_mode='r')
        z = unit(np.asarray(bank[indices], dtype=np.float64))
        gap_rows = []
        rank_link = []
        for gap in range(1, 37):
            left = z[:, :72 - gap] if False else np.concatenate([z[:, gap:], z[:, :gap]], axis=1)
            # circular shift
            shifted = np.roll(z, -gap, axis=1)
            distance = 1 - np.sum(z * shifted, axis=-1)
            gap_rows.append(dict(degrees=gap * 5, distance=float(distance.mean()), std=float(distance.std())))
            if gap in (1, 2, 6, 18, 36):
                margins = []
                aps = []
                for start in range(72):
                    query = z[:, start]
                    gallery = shifted[:, start]
                    sims = query @ gallery.T
                    positive = np.diag(sims)
                    negative = np.maximum(sims.max(1) - np.where(np.eye(len(sims)), sims.max(), 0).max() * 0, 
                                           np.max(sims + np.eye(len(sims)) * -2, axis=1))
                    # max off-diagonal
                    off = sims.copy()
                    np.fill_diagonal(off, -2)
                    negative = off.max(1)
                    margins.append(float((positive - negative).mean()))
                    ahead = (off >= positive[:, None] - 1e-5).sum(1)
                    aps.append(float(np.mean(1 / (ahead + 1))))
                identity.setdefault(name, []).append(dict(degrees=gap * 5, margin=float(np.mean(margins)),
                                                         ap=float(np.mean(aps))))
        for spin in z:
            geodesic = []
            feature = []
            for i in range(72):
                for j in range(i + 1, 72):
                    gap = min(j - i, 72 - (j - i))
                    geodesic.append(gap)
                    feature.append(1 - float(np.dot(spin[i], spin[j])))
            rank_link.append(spearman(np.array(geodesic), np.array(feature)))
        errors = []
        for index, row in enumerate(lock['pose_rows']):
            ok = passed[row['spin_id']]
            gallery = [a for a in range(0, 72, 6) if a in ok]
            queries = [a for a in range(0, 72, 2) if a % 6 and a in ok and a - a % 6 in gallery and (a - a % 6 + 6) % 72 in gallery]
            if not queries:
                continue
            chosen = np.array(gallery)[(z[index, queries] @ z[index, gallery].T).argmax(1)]
            delta = np.abs(chosen - np.array(queries))
            errors.append(float(5 * np.minimum(delta, 72 - delta).mean()))
        curves[name] = gap_rows
        pose_mae[name] = float(np.mean(errors))
        curves[name + '_link'] = float(np.nanmean(rank_link))
    # reshape identity
    packed = {name: identity[name] for name in NAMES}
    distance = {name: [dict(degrees=row['degrees'], distance=row['distance'], std=row['std'])
                       for row in curves[name] if row['degrees'] in (5, 10, 30, 90, 180)] for name in NAMES}
    link = {name: curves[name + '_link'] for name in NAMES}
    return dict(distance=distance, viewpoint_link=link, pose_mae=pose_mae, identity=packed)


def main():
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    queries = [row for row in data['rows'] if row['role'] == 'query']
    names = list(dict.fromkeys(key for row in queries for key in row['series']))
    import torch
    heads = Heads()
    with torch.inference_mode():
        encoded = encode_paths(heads, [cache / Path(name).name for name in names])
    banks = {name: dict(zip(names, encoded[name], strict=True)) for name in NAMES}
    report = dict(toybox_object_link=toybox_link(), toybox_lag=lag_curve(banks, queries), abo=abo_curves())
    (OUT / 'storyline.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(link=report['toybox_object_link'], pose=report['abo']['pose_mae'],
                          viewpoint_link=report['abo']['viewpoint_link']), indent=1))


if __name__ == '__main__':
    main()
