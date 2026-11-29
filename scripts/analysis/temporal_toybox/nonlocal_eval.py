"""Score the nonlocal arm on the locked readouts. Does not overwrite seed-0 results."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/temporal_toybox')]
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.metrics.trajectory import log_speed_jerk, window_scores
from eval_smooth_representation_main import family_flags
from surface import Model, pooled
import dev_eval

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
spec = importlib.util.spec_from_file_location('temporal_eval', ROOT / 'scripts/analysis/temporal_toybox/evaluate.py')
temporal_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(temporal_eval)


class Head:
    def __init__(self):
        self.model = Model()
        state = torch.load(OUT / 'nonlocal/checkpoint.pt', map_location='cpu', weights_only=False)
        self.model.net.load_lora_state(state['model'])
        self.tail = __import__('copy').deepcopy(self.model.bb.blocks[8:])

    def features(self, rgb):
        bb = self.model.bb
        with torch.autocast('cuda', dtype=torch.bfloat16):
            image = __import__('smoothie.models.smoothie', fromlist=['normalize_uint8']).normalize_uint8(
                rgb.permute(0, 3, 1, 2), 'cuda')
            x = bb.prepare_tokens_with_masks(image)
            for block in bb.blocks[:8]:
                x = block(x)
            for block in self.tail:
                x = block(x)
            patches = bb.norm(x)[:, 1:].float()
        return F.normalize(patches, dim=-1)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def bootstrap(diff):
    draw = diff[np.random.default_rng(0).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    return dict(delta=float(diff.mean()), ci95=np.quantile(draw, [0.025, 0.975]).tolist())


def toybox(head):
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
    encoded = []
    for start in range(0, len(unique), 32):
        images = []
        for name in unique[start:start + 32]:
            from PIL import Image
            with Image.open(cache / Path(name).name) as im:
                images.append(np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        rgb = torch.from_numpy(np.stack(images)).cuda()
        encoded.append(pooled(head.features(rgb), torch.ones(len(images), 24, 24, device='cuda')).cpu().numpy())
    bank = dict(zip(unique, np.concatenate(encoded), strict=True))
    rows = []
    for row in queries:
        peers = [item for item in queries if item['category'] == row['category']]
        gallery_keys = [key for item in peers for key in item['rxplus']]
        ids = [item['id'] for item in peers for _ in item['rxplus']]
        q = np.stack([bank[key] for key in row['ryplus']])
        gallery = np.stack([bank[key] for key in gallery_keys])
        seq = np.stack([bank[key] for key in row['series']])
        ret = retrieval_scores_tie_aware(q, [row['id']] * len(q), gallery, ids)
        rows.append(dict(id=row['category'] + '/' + row['id'], map=ret['mAP'],
                         distance=float((1 - (seq[1:] * seq[:-1]).sum(1)).mean())))
    return rows


def development(head):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    count = len(lock['abo'])
    values = np.lib.format.open_memmap(OUT / 'nonlocal_abo.npy', mode='w+', dtype='f', shape=(count, 768))
    for start in range(0, count, 32):
        sl = slice(start, min(start + 32, count))
        valid = torch.from_numpy(mask[sl].copy()).cuda()
        tokens = head.features(torch.from_numpy(rgb[sl].copy()).cuda())
        values[sl] = pooled(tokens, valid).cpu().numpy()
    values.flush()
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])
    means = unit(np.stack([values[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
    flags = family_flags(labels, fit_labels, means, values[lock['cat_indices']].astype('d'))
    category = float(np.mean([flags['category'][labels == c].mean() for c in np.unique(labels)]))
    traj = dev_eval.trajectory(lock, values)
    z = unit(np.asarray(values[np.array(lock['pose_indices'])], dtype=np.float64))
    catalog = json.loads((ROOT / 'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    passed = {row['spin_id']: set(row['passed']) for row in catalog}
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
    shifted = np.roll(z, -18, axis=1)
    aps = []
    for start in range(72):
        sims = z[:, start] @ shifted[:, start].T
        positive = np.diag(sims)
        off = sims.copy()
        np.fill_diagonal(off, -2)
        ahead = (off >= positive[:, None] - 1e-5).sum(1)
        aps.append(float(np.mean(1 / (ahead + 1))))
    return dict(macro_category=category, global_d5=traj['global_d5'], global_d90=traj['global_d90'],
                pose_mae=float(np.mean(errors)), identity_ap_90=float(np.mean(aps)))


def main():
    prior = json.loads((OUT / 'toybox.json').read_text())['objects']
    head = Head()
    with torch.inference_mode():
        rows = toybox(head)
        abo = development(head)
    smooth = {row['id']: row for row in prior['smooth']}
    control = {row['id']: row for row in prior['control']}
    distance = np.array([row['distance'] - smooth[row['id']]['distance'] for row in rows])
    # criterion is Smooth - Nonlocal, so stored smooth minus new
    distance = np.array([smooth[row['id']]['distance'] - row['distance'] for row in rows])
    retrieval = np.array([smooth[row['id']]['map'] - row['map'] for row in rows])
    versus_control_map = np.array([row['map'] - control[row['id']]['map'] for row in rows])
    report = dict(
        toybox_distance=dict(shifted=float(np.mean([row['distance'] for row in rows])),
                             smooth_minus_nonlocal=bootstrap(distance)),
        toybox_map=dict(shifted=float(np.mean([row['map'] for row in rows])),
                        smooth_minus_nonlocal=bootstrap(retrieval),
                        nonlocal_minus_control=bootstrap(versus_control_map)),
        abo=abo,
        objects=rows,
    )
    distance_pass = report['toybox_distance']['smooth_minus_nonlocal']['ci95'][1] < 0
    retrieval_pass = (report['toybox_map']['smooth_minus_nonlocal']['delta'] >= 0.005
                      and report['toybox_map']['smooth_minus_nonlocal']['ci95'][0] > 0)
    report['adjacency_specific'] = bool(distance_pass and retrieval_pass)
    (OUT / 'nonlocal/evaluation.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({key: value for key, value in report.items() if key != 'objects'}, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
