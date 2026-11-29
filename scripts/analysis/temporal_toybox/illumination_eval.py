"""Evaluate Mixed and Illumination against the protocol locked before training."""
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/selective_davis'), str(ROOT / 'scripts/analysis/temporal_toybox')]
from cache_anchor_motion import load_pair_table, local_distances, retrieval_by_object
from eval_smooth_representation_main import family_flags, pose, unit
from pilot_second_order import collect_windows, window_vector
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.storage import exclusive_memmap, publish_memmap
from smoothie.metrics.trajectory import log_speed_jerk, window_scores
from surface import Model, pooled
from train_instance_aware import HIGH, LOW
import dev_eval

OUT = ROOT / 'outputs/smoothie_analysis/illumination_pairs'
CACHE = Path('/dev/shm/illumination_pairs')
NAMES = ('frozen', 'mixed', 'illum')
PRIOR = json.loads((ROOT / 'outputs/smoothie_analysis/temporal_toybox/evaluation.json').read_text())


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        for name in NAMES:
            if name != 'frozen':
                state = torch.load(OUT / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
                if state['step'] != 4000:
                    raise SystemExit(f'{name} stopped at {state["step"]}')
                self.model.net.load_lora_state(state['model'])
            self.tails[name] = __import__('copy').deepcopy(self.model.bb.blocks[8:])

    def features(self, rgb):
        bb = self.model.bb
        with torch.autocast('cuda', dtype=torch.bfloat16):
            image = __import__('smoothie.models.smoothie', fromlist=['normalize_uint8']).normalize_uint8(
                rgb.permute(0, 3, 1, 2), 'cuda')
            x = bb.prepare_tokens_with_masks(image)
            for block in bb.blocks[:8]:
                x = block(x)
        for name, layers in self.tails.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                y = x
                for block in layers:
                    y = block(y)
                patches = bb.norm(y)[:, 1:].float()
            yield name, F.normalize(patches, dim=-1)


def bootstrap(diff):
    draw = diff[np.random.default_rng(0).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    return dict(delta=float(diff.mean()), ci95=[float(x) for x in np.quantile(draw, [0.025, 0.975])])


def encode_pairs(heads, array):
    objects, pairs = array.shape[:2]
    flat = np.ascontiguousarray(array.reshape(-1, 336, 336, 3))
    banks = {name: [] for name in NAMES}
    for start in range(0, len(flat), 32):
        got = dict(heads.features(torch.from_numpy(flat[start:start + 32]).cuda()))
        for name in NAMES:
            banks[name].append(pooled(got[name], torch.ones(got[name].shape[0], 24, 24, device='cuda')).cpu().numpy())
    out = {}
    for name in NAMES:
        z = np.concatenate(banks[name]).reshape(objects, pairs, 2, 768)
        out[name] = 1 - np.sum(z[:, :, 0] * z[:, :, 1], axis=-1)
    return out


def object_means(dist, mask):
    return np.array([row[sel].mean() if sel.any() else np.nan for row, sel in zip(dist, mask)])


def holdout(heads):
    valid = np.load(CACHE / 'hold_valid.npy')
    keep = valid.any(1)
    light = encode_pairs(heads, np.load(CACHE / 'hold_light.npy', mmap_mode='r'))
    five = encode_pairs(heads, np.load(CACHE / 'hold_five.npy', mmap_mode='r'))
    report = dict(objects=int(keep.sum()), illumination={}, five={})
    for key, values, mask in (('illumination', light, valid), ('five', five, np.repeat(keep[:, None], five['frozen'].shape[1], axis=1))):
        reduced = {name: object_means(values[name], mask)[keep] for name in NAMES}
        for name in NAMES:
            report[key][name] = float(reduced[name].mean())
        report[key]['versus_mixed'] = bootstrap(reduced['illum'] - reduced['mixed'])
        report[key]['versus_frozen'] = bootstrap(reduced['illum'] - reduced['frozen'])
    return report


def toybox(heads):
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    queries = [row for row in data['rows'] if row['role'] == 'query']
    names = []
    for row in data['rows']:
        names.extend(row['rxplus'])
        if row['role'] == 'query':
            names.extend(row['ryplus'])
            names.extend(row['series'])
    unique = list(dict.fromkeys(names))
    encoded = {name: [] for name in NAMES}
    for start in range(0, len(unique), 32):
        images = []
        for name in unique[start:start + 32]:
            with Image.open(cache / Path(name).name) as im:
                images.append(np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        got = dict(heads.features(torch.from_numpy(np.stack(images)).cuda()))
        for name in NAMES:
            encoded[name].append(pooled(got[name], torch.ones(got[name].shape[0], 24, 24, device='cuda')).cpu().numpy())
    banks = {name: dict(zip(unique, np.concatenate(encoded[name]), strict=True)) for name in NAMES}
    per = {name: [] for name in NAMES}
    for row in queries:
        peers = [item for item in queries if item['category'] == row['category']]
        gallery_keys = [key for item in peers for key in item['rxplus']]
        ids = [item['id'] for item in peers for _ in item['rxplus']]
        for name in NAMES:
            q = np.stack([banks[name][key] for key in row['ryplus']])
            gallery = np.stack([banks[name][key] for key in gallery_keys])
            seq = np.stack([banks[name][key] for key in row['series']])
            ret = retrieval_scores_tie_aware(q, [row['id']] * len(q), gallery, ids)
            jerks = []
            for index in range(3):
                value = log_speed_jerk(seq[index:index + 5])
                if value is not None and window_scores(seq[index:index + 5]) is not None:
                    jerks.append(value)
            per[name].append(dict(id=row['category'] + '/' + row['id'], map=ret['mAP'],
                                   distance=float((1 - (seq[1:] * seq[:-1]).sum(1)).mean()),
                                   jerk=float(np.mean(jerks))))
    summary = {}
    for key in ('map', 'distance', 'jerk'):
        illum = np.array([row[key] for row in per['illum']])
        mixed = np.array([row[key] for row in per['mixed']])
        frozen = np.array([row[key] for row in per['frozen']])
        summary[key] = dict(frozen=float(frozen.mean()), mixed=float(mixed.mean()), illum=float(illum.mean()),
                            versus_mixed=bootstrap(illum - mixed), versus_frozen=bootstrap(illum - frozen))
    if abs(summary['map']['frozen'] - PRIOR['toybox']['map']['frozen']) > 0.002:
        raise SystemExit('frozen Toybox mAP does not match the stored evaluation')
    (OUT / 'toybox.json').write_text(json.dumps(dict(summary=summary, objects=per)))
    return summary


def family_rows(lock, bank):
    rows = lock['pose_rows']
    z = bank[lock['pose_indices']].astype('d')
    table = {(row['spin_id'], azimuth): z[index, azimuth] for index, row in enumerate(rows) for azimuth in range(72)}
    pairs = load_pair_table({row['spin_id'] for row in rows})
    distances = local_distances(table, rows, pairs, LOW, HIGH)
    windows = []
    for window in collect_windows(rows, pairs, LOW, HIGH):
        points = window_vector(table, window)
        val = window_scores(points)
        windows.append(dict(family=window['family'], alpha=None if val is None else val['alpha_h'],
                            jerk=log_speed_jerk(points)))
    return distances, windows


def align_families(tables):
    distances = {name: tables[name][0] for name in NAMES}
    families = sorted(set.intersection(*(set(item) for item in distances.values())))
    if any(distances[name][family]['d90'] is None for name in NAMES for family in families):
        raise SystemExit('a family is missing the 90 degree distance')
    shared = []
    count = len(tables['frozen'][1])
    for index in range(count):
        if all(tables[name][1][index]['jerk'] is not None and tables[name][1][index]['alpha'] is not None for name in NAMES):
            shared.append(index)
    buckets = {name: defaultdict(list) for name in NAMES}
    for index in shared:
        for name in NAMES:
            row = tables[name][1][index]
            buckets[name][row['family']].append((row['alpha'], row['jerk']))
    present = [family for family in families if all(buckets[name][family] for name in NAMES)]
    aligned = {}
    for name in NAMES:
        aligned[name] = dict(
            d5=np.array([distances[name][family]['d5'] for family in families]),
            d90=np.array([distances[name][family]['d90'] for family in families]),
            jerk=np.array([np.mean([item[1] for item in buckets[name][family]]) for family in present]),
            turning=np.array([np.mean([item[0] for item in buckets[name][family]]) for family in present]))
    return aligned, len(families), len(present), len(shared)


def identity_ap(bank, lock, gap=18):
    z = unit(np.asarray(bank[lock['pose_indices']], dtype=np.float64))
    shifted = np.roll(z, -gap, axis=1)
    aps = []
    for start in range(72):
        sims = z[:, start] @ shifted[:, start].T
        positive = np.diag(sims)
        off = sims.copy()
        np.fill_diagonal(off, -2)
        ahead = (off >= positive[:, None] - 1e-5).sum(1)
        aps.append(float(np.mean(1 / (ahead + 1))))
    return float(np.mean(aps))


def development(heads):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    banks, partials = {}, {}
    for name in NAMES:
        banks[name], partials[name] = exclusive_memmap(OUT / f'{name}_pooled.npy', dtype='f', shape=(len(rgb), 768))
    for start in range(0, len(rgb), 32):
        sl = slice(start, start + 32)
        valid = torch.from_numpy(mask[sl].copy()).cuda()
        got = dict(heads.features(torch.from_numpy(rgb[sl].copy()).cuda()))
        for name in NAMES:
            banks[name][sl] = pooled(got[name], valid).cpu().numpy()
    for name in NAMES:
        publish_memmap(banks[name], partials[name], OUT / f'{name}_pooled.npy')
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])
    core = lock['core']
    report = {}
    raw = {}
    for name, values in banks.items():
        means = unit(np.stack([values[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
        flags = family_flags(labels, fit_labels, means, values[lock['cat_indices']].astype('d'))
        retrieval = retrieval_by_object(dict(zip((row['frame'] for row in core), values[len(lock['abo']):], strict=True)), core)
        raw[name] = family_rows(lock, values)
        pose_mae = float(np.mean(pose(lock['pose_rows'], values[lock['pose_indices']].astype('d'))))
        official = dev_eval.trajectory(lock, values)
        if name == 'frozen':
            if abs(official['global_d5'] - PRIOR['development']['frozen']['d5']) > 1e-6:
                raise SystemExit('frozen d5 does not match the stored evaluation')
            if abs(official['log_speed_second'] - PRIOR['development']['frozen']['jerk']) > 1e-6:
                raise SystemExit('frozen jerk does not match the stored evaluation')
        ordered = [retrieval[key]['mAP'] for key in sorted(retrieval)]
        report[name] = dict(macro_category=float(np.mean([flags['category'][labels == c].mean() for c in np.unique(labels)])),
                            core_map=float(np.mean(ordered)), core_objects=ordered, pose_mae=pose_mae,
                            identity_ap_90=identity_ap(values, lock), official_d5=official['global_d5'],
                            official_jerk=official['log_speed_second'])
    aligned, n_d5, n_jerk, n_windows = align_families(raw)
    for name in NAMES:
        report[name].update(d5=float(aligned[name]['d5'].mean()), d90=float(aligned[name]['d90'].mean()),
                            jerk=float(aligned[name]['jerk'].mean()), turning=float(aligned[name]['turning'].mean()),
                            families=n_d5, jerk_families=n_jerk, shared_windows=n_windows)
    if abs(report['frozen']['macro_category'] - PRIOR['development']['frozen']['macro_category']) > 0.002:
        raise SystemExit('frozen category does not match the stored evaluation')
    contrast = {}
    for key in ('d5', 'jerk', 'turning'):
        contrast[key] = dict(versus_mixed=bootstrap(aligned['illum'][key] - aligned['mixed'][key]),
                             versus_frozen=bootstrap(aligned['illum'][key] - aligned['frozen'][key]))
    core_i = np.array(report['illum']['core_objects'])
    core_m = np.array(report['mixed']['core_objects'])
    core_f = np.array(report['frozen']['core_objects'])
    contrast['core_map'] = dict(versus_mixed=bootstrap(core_i - core_m), versus_frozen=bootstrap(core_i - core_f))
    (OUT / 'development.json').write_text(json.dumps(dict(models=report, contrast=contrast)))
    return report, contrast


def davis(heads):
    spec = importlib.util.spec_from_file_location('davis_predict', ROOT / 'scripts/analysis/selective_davis/predict.py')
    predict = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict)
    metrics = importlib.util.spec_from_file_location('davis_metrics', ROOT / 'scripts/analysis/selective_davis/metrics_run.py')
    scorer = importlib.util.module_from_spec(metrics)
    metrics.loader.exec_module(scorer)
    protocol = json.loads((ROOT / 'outputs/smoothie_analysis/selective_davis/protocol.json').read_text())
    predict.OUT = OUT / 'davis'
    scorer.OUT = predict.OUT
    predict.OUT.mkdir(parents=True, exist_ok=True)
    (predict.OUT / 'protocol.json').write_text(json.dumps(protocol))
    reference = predict.OUT / 'reference'
    reference.mkdir(exist_ok=True)
    source = ROOT / 'outputs/smoothie_analysis/selective_davis/reference/metrics.py'
    (reference / 'metrics.py').write_bytes(source.read_bytes())
    for name, spec_row in protocol['sequences'].items():
        if not (predict.OUT / 'predicted' / f'{name}.json').exists():
            predict.sequence(name, spec_row, heads.model.bb, heads.tails)
    pooled = {key: [] for key in NAMES}
    for name, spec_row in protocol['sequences'].items():
        for key in NAMES:
            scorer.score(name, key, spec_row)
            row = json.loads((predict.OUT / 'scores' / key / f'{name}.json').read_text())
            pooled[key].append(np.array(row['object_means'], dtype=float))
    summary = {}
    values = {}
    for key, parts in pooled.items():
        stacked = np.concatenate(parts)
        values[key] = stacked.mean(1)
        summary[key] = dict(J=float(stacked[:, 0].mean()), F=float(stacked[:, 1].mean()),
                            JF=float(stacked.mean()), objects=int(len(stacked)))
    if abs(summary['frozen']['JF'] - PRIOR['davis']['frozen']['JF']) > 0.005:
        raise SystemExit('frozen DAVIS J&F does not match the stored evaluation')
    summary['versus_mixed'] = bootstrap(values['illum'] - values['mixed'])
    summary['versus_frozen'] = bootstrap(values['illum'] - values['frozen'])
    (OUT / 'davis.json').write_text(json.dumps(summary))
    return summary


def verdict(hold, toy, dev, contrast, video):
    illum, mixed, frozen = (dev[name] for name in ('illum', 'mixed', 'frozen'))
    checks = {
        'illumination_vs_mixed': hold['illumination']['versus_mixed']['ci95'][1] < 0,
        'illumination_vs_frozen': hold['illumination']['versus_frozen']['ci95'][1] < 0,
        'holdout_five_vs_mixed': hold['five']['versus_mixed']['ci95'][1] < 0,
        'holdout_five_vs_frozen': hold['five']['illum'] <= hold['five']['frozen'],
        'abo_d5_vs_mixed': contrast['d5']['versus_mixed']['ci95'][1] < 0,
        'abo_d5_vs_frozen': illum['d5'] <= frozen['d5'],
        'abo_jerk_vs_mixed': contrast['jerk']['versus_mixed']['ci95'][1] < 0,
        'abo_jerk_vs_frozen': illum['jerk'] <= frozen['jerk'],
        'turning': illum['turning'] <= mixed['turning'] + 0.5,
        'category': frozen['macro_category'] - illum['macro_category'] <= 0.01,
        'pose': illum['pose_mae'] <= frozen['pose_mae'] + 0.5,
        'd90': illum['d90'] >= 0.90 * frozen['d90'],
        'identity_ap': illum['identity_ap_90'] >= frozen['identity_ap_90'] and illum['identity_ap_90'] >= mixed['identity_ap_90'] - 0.005,
        'toybox_vs_mixed': toy['map']['versus_mixed']['delta'] >= 0.005 and toy['map']['versus_mixed']['ci95'][0] > 0,
        'toybox_vs_frozen': toy['map']['versus_frozen']['ci95'][0] > 0,
        'core_vs_mixed': contrast['core_map']['versus_mixed']['delta'] >= 0.005 and contrast['core_map']['versus_mixed']['ci95'][0] > 0,
        'core_vs_frozen': illum['core_map'] >= frozen['core_map'],
        'davis_vs_mixed': video['illum']['JF'] >= video['mixed']['JF'] - 0.01,
        'davis_vs_frozen': video['illum']['JF'] >= video['frozen']['JF'] - 0.01,
    }
    return dict(passed=all(checks.values()), checks=checks)


def main():
    begun = time.time()
    heads = Heads()
    with torch.inference_mode():
        hold = holdout(heads)
        toy = toybox(heads)
        dev, contrast = development(heads)
        video = davis(heads)
    result = verdict(hold, toy, dev, contrast, video)
    (OUT / 'verdict.json').write_text(json.dumps(dict(
        holdout=hold, toybox=toy, development={k: {key: value for key, value in row.items() if key != 'core_objects'}
                                               for k, row in dev.items()},
        contrast=contrast, davis={k: v for k, v in video.items() if k in NAMES or k.startswith('versus')},
        verdict=result, eval_s=time.time() - begun), indent=1))
    print(json.dumps(dict(passed=result['passed'], eval_s=round(time.time() - begun, 1), checks=result['checks'])), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
