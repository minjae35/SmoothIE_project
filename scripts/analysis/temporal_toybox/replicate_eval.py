"""Score the seed-1 and seed-2 temporal replicas with the seed-0 readouts."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/selective_davis'), str(ROOT / 'scripts/analysis/temporal_toybox')]
from cache_anchor_motion import retrieval_by_object
from eval_smooth_representation_main import family_flags, pose, unit
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.storage import exclusive_memmap, publish_memmap
from smoothie.metrics.trajectory import log_speed_jerk, window_scores
from surface import Model, pooled
import dev_eval

PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
BASE = PRIOR / 'replicates'
NAMES = ('frozen', 's1_control', 's1_smooth', 's2_control', 's2_smooth')
PATHS = {
    's1_control': BASE / 'seed1/control/checkpoint.pt',
    's1_smooth': BASE / 'seed1/smooth/checkpoint.pt',
    's2_control': BASE / 'seed2/control/checkpoint.pt',
    's2_smooth': BASE / 'seed2/smooth/checkpoint.pt',
}


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        for name in NAMES:
            if name != 'frozen':
                state = torch.load(PATHS[name], map_location='cpu', weights_only=False)
                if state['step'] != 4000:
                    raise SystemExit(f'{name} has {state["step"]} steps')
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
    frozen_map = float(np.mean([row['map'] for row in per['frozen']]))
    stored = json.loads((PRIOR / 'evaluation.json').read_text())['toybox']['map']['frozen']
    if abs(frozen_map - stored) > 0.002:
        raise SystemExit(f'frozen Toybox mAP {frozen_map} does not match {stored}')
    (BASE / 'toybox.json').write_text(json.dumps(per))
    return per


def development(heads):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    banks, partials = {}, {}
    for name in NAMES:
        banks[name], partials[name] = exclusive_memmap(BASE / f'{name}_pooled.npy', dtype='f', shape=(len(rgb), 768))
    for start in range(0, len(rgb), 32):
        sl = slice(start, start + 32)
        valid = torch.from_numpy(mask[sl].copy()).cuda()
        got = dict(heads.features(torch.from_numpy(np.ascontiguousarray(rgb[sl])).cuda()))
        for name in NAMES:
            banks[name][sl] = pooled(got[name], valid).cpu().numpy()
    for name in NAMES:
        publish_memmap(banks[name], partials[name], BASE / f'{name}_pooled.npy')
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])
    report = {}
    for name, values in banks.items():
        means = unit(np.stack([values[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
        flags = family_flags(labels, fit_labels, means, values[lock['cat_indices']].astype('d'))
        retrieval = retrieval_by_object(
            dict(zip((row['frame'] for row in lock['core']), values[len(lock['abo']):], strict=True)), lock['core'])
        ordered = [retrieval[key]['mAP'] for key in sorted(retrieval)]
        traj = dev_eval.trajectory(lock, values)
        view = pose(lock['pose_rows'], values[lock['pose_indices']].astype('d'))
        report[name] = dict(
            macro_category=float(np.mean([flags['category'][labels == c].mean() for c in np.unique(labels)])),
            core_map=float(np.mean(ordered)), core_objects=ordered,
            d5=traj['global_d5'], jerk=traj['log_speed_second'], turning=traj['turning_deg'],
            pose_mae=float(np.mean(view)))
    stored = json.loads((PRIOR / 'evaluation.json').read_text())['development']['frozen']
    if abs(report['frozen']['macro_category'] - stored['macro_category']) > 0.002:
        raise SystemExit('frozen category does not match the stored evaluation')
    if abs(report['frozen']['d5'] - stored['d5']) > 1e-6:
        raise SystemExit('frozen d5 does not match the stored evaluation')
    (BASE / 'development.json').write_text(json.dumps(report))
    return report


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


def davis(heads):
    spec = importlib.util.spec_from_file_location('davis_predict', ROOT / 'scripts/analysis/selective_davis/predict.py')
    predict = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict)
    metrics = importlib.util.spec_from_file_location('davis_metrics', ROOT / 'scripts/analysis/selective_davis/metrics_run.py')
    scorer = importlib.util.module_from_spec(metrics)
    metrics.loader.exec_module(scorer)
    protocol = json.loads((PRIOR / '../selective_davis/protocol.json').read_text())
    predict.OUT = BASE / 'davis'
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
    summary = {}
    values = {}
    for key in NAMES:
        rows = []
        for name, spec_row in protocol['sequences'].items():
            scorer.score(name, key, spec_row)
            row = json.loads((predict.OUT / 'scores' / key / f'{name}.json').read_text())
            rows.append(np.array(row['object_means'], dtype=float))
        stacked = np.concatenate(rows)
        values[key] = stacked.mean(1)
        summary[key] = dict(J=float(stacked[:, 0].mean()), F=float(stacked[:, 1].mean()), JF=float(stacked.mean()))
    stored = json.loads((PRIOR / 'davis.json').read_text())['frozen']['JF']
    if abs(summary['frozen']['JF'] - stored) > 0.005:
        raise SystemExit('frozen DAVIS does not match the stored evaluation')
    (BASE / 'davis.json').write_text(json.dumps(dict(summary=summary, objects={k: v.tolist() for k, v in values.items()})))
    return summary


def main():
    begun = time.time()
    heads = Heads()
    with torch.inference_mode():
        per = toybox(heads)
        dev = development(heads)
        video = davis(heads)
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    for name in NAMES:
        bank = np.load(BASE / f'{name}_pooled.npy', mmap_mode='r')
        dev[name]['identity_ap_90'] = identity_ap(bank, lock)
    (BASE / 'development.json').write_text(json.dumps(dev))
    (BASE / 'eval_time.json').write_text(json.dumps(dict(eval_s=time.time() - begun)))
    print(json.dumps(dict(eval_s=round(time.time() - begun, 1), frozen_map=float(np.mean([row['map'] for row in per['frozen']])),
                          davis={k: video[k]['JF'] for k in NAMES})), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
