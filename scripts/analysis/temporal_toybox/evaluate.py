"""Score the two temporal models on the locked Toybox, ABO, CORe50 and DAVIS readouts."""
import importlib.util, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/selective_davis')]
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.storage import exclusive_memmap, publish_memmap
from smoothie.metrics.trajectory import log_speed_jerk, window_scores
from cache_anchor_motion import retrieval_by_object
from eval_smooth_representation_main import family_flags, pose, unit
from surface import Model, pooled
import dev_eval

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
NAMES = ('frozen', 'control', 'smooth')


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        for name in NAMES:
            if name != 'frozen':
                state = torch.load(OUT / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
                self.model.net.load_lora_state(state['model'])
            self.tails[name] = __import__('copy').deepcopy(self.model.bb.blocks[8:])

    def features(self, rgb):
        bb = self.model.bb
        with torch.autocast('cuda', dtype=torch.bfloat16):
            x = bb.prepare_tokens_with_masks(__import__('smoothie.models.smoothie', fromlist=['normalize_uint8']).normalize_uint8(rgb.permute(0, 3, 1, 2), 'cuda'))
            for block in bb.blocks[:8]:
                x = block(x)
        for name, layers in self.tails.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                y = x
                for block in layers:
                    y = block(y)
                patches = bb.norm(y)[:, 1:].float()
            yield name, F.normalize(patches, dim=-1)


def encode_paths(heads, paths):
    banks = {name: [] for name in NAMES}
    for start in range(0, len(paths), 32):
        images = []
        for path in paths[start:start + 32]:
            with Image.open(path) as im:
                images.append(np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        rgb = torch.from_numpy(np.stack(images)).cuda()
        got = dict(heads.features(rgb))
        for name in NAMES:
            banks[name].append(pooled(got[name], torch.ones(got[name].shape[0], 24, 24, device='cuda')).cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in banks.items()}


def bootstrap(diff):
    draw = diff[np.random.default_rng(0).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    return dict(delta=float(diff.mean()), ci95=np.quantile(draw, [0.025, 0.975]).tolist())


def toybox(heads):
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    queries = [row for row in data['rows'] if row['role'] == 'query']
    refs = [row for row in data['rows'] if row['role'] == 'ref']
    names = []
    for row in data['rows']:
        names.extend(row['rxplus'])
        if row['role'] == 'query':
            names.extend(row['ryplus'])
            names.extend(row['series'])
    unique = list(dict.fromkeys(names))
    encoded = encode_paths(heads, [cache / Path(name).name for name in unique])
    banks = {name: dict(zip(unique, encoded[name], strict=True)) for name in NAMES}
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
        smooth = np.array([row[key] for row in per['smooth']])
        control = np.array([row[key] for row in per['control']])
        frozen = np.array([row[key] for row in per['frozen']])
        summary[key] = dict(frozen=float(frozen.mean()), control=float(control.mean()), smooth=float(smooth.mean()),
                            versus_control=bootstrap(smooth - control), versus_frozen=bootstrap(smooth - frozen))
    (OUT / 'toybox.json').write_text(json.dumps(dict(summary=summary, objects=per), indent=1))
    return summary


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
    for name, values in banks.items():
        means = unit(np.stack([values[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
        flags = family_flags(labels, fit_labels, means, values[lock['cat_indices']].astype('d'))
        retrieval = retrieval_by_object(dict(zip((row['frame'] for row in core), values[len(lock['abo']):], strict=True)), core)
        traj = dev_eval.trajectory(lock, values)
        report[name] = dict(macro_category=float(np.mean([flags['category'][labels == c].mean() for c in np.unique(labels)])),
                            core_map=float(np.mean([row['mAP'] for row in retrieval.values()])),
                            trajectory=traj)
    (OUT / 'development.json').write_text(json.dumps(report, indent=1))
    return report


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
    tails = heads.tails
    for name, spec_row in protocol['sequences'].items():
        if not (predict.OUT / 'predicted' / f'{name}.json').exists():
            predict.sequence(name, spec_row, heads.model.bb, tails)
    pooled = {key: [] for key in NAMES}
    for name, spec_row in protocol['sequences'].items():
        for key in NAMES:
            scorer.score(name, key, spec_row)
            row = json.loads((predict.OUT / 'scores' / key / f'{name}.json').read_text())
            pooled[key].append(np.array(row['object_means'], dtype=float))
    summary = {}
    for key, parts in pooled.items():
        values = np.concatenate(parts)
        summary[key] = dict(J=float(values[:, 0].mean()), F=float(values[:, 1].mean()),
                            JF=float(values.mean()), objects=int(len(values)))
    (OUT / 'davis.json').write_text(json.dumps(summary, indent=1))
    return summary


def main():
    heads = Heads()
    with torch.inference_mode():
        toy = toybox(heads)
        dev = development(heads)
        video = davis(heads)
    (OUT / 'evaluation.json').write_text(json.dumps(dict(toybox=toy, development={k: {key: value for key, value in row.items() if key != 'trajectory'} | {'jerk': row['trajectory']['log_speed_second'], 'd5': row['trajectory']['global_d5']} for k, row in dev.items()}, davis=video), indent=1))


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
