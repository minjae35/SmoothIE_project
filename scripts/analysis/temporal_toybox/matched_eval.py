"""Score the two new arms on the existing development readouts. Does not touch the 73 held-out objects."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/temporal_toybox')]
from eval_smooth_representation_main import family_flags
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from surface import Model, pooled
import dev_eval

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/matched'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
NAMES = ('strong_local', 'weak_nonlocal')
FROZEN_CATEGORY = 0.8845588235294117
FROZEN_IDENTITY = 0.8254318993972354
FROZEN_POSE = 17.87431539412217


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    return json.loads(blob)


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        for name in NAMES:
            state = torch.load(OUT / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
            if state['step'] != 4000 or state['seed'] != 0:
                raise SystemExit(f'{name} is not the locked 4000-step seed-0 run')
            self.model.net.load_lora_state(state['model'])
            self.tails[name] = __import__('copy').deepcopy(self.model.bb.blocks[8:])

    def features(self, rgb):
        bb = self.model.bb
        norm = __import__('smoothie.models.smoothie', fromlist=['normalize_uint8']).normalize_uint8
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = bb.prepare_tokens_with_masks(norm(rgb.permute(0, 3, 1, 2), 'cuda'))
            for block in bb.blocks[:8]:
                hidden = block(hidden)
        out = {}
        for name, layers in self.tails.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                tokens = hidden
                for block in layers:
                    tokens = block(tokens)
                patches = bb.norm(tokens)[:, 1:].float()
            out[name] = F.normalize(patches, dim=-1)
        return out


def bootstrap(diff):
    draw = diff[np.random.default_rng(0).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(delta=float(diff.mean()), ci95=[float(low), float(high)])


def toybox(heads):
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    queries = [row for row in data['rows'] if row['role'] == 'query']
    if len(queries) != 72:
        raise SystemExit(f'expected the existing 72 queries, found {len(queries)}')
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
        got = heads.features(torch.from_numpy(np.stack(images)).cuda())
        mask = torch.ones(len(images), 24, 24, device='cuda')
        for name in NAMES:
            encoded[name].append(pooled(got[name], mask).cpu().numpy())
    banks = {name: dict(zip(unique, np.concatenate(encoded[name]), strict=True)) for name in NAMES}
    rows = {name: [] for name in NAMES}
    for row in queries:
        peers = [item for item in queries if item['category'] == row['category']]
        gallery_keys = [key for item in peers for key in item['rxplus']]
        ids = [item['id'] for item in peers for _ in item['rxplus']]
        for name in NAMES:
            query = np.stack([banks[name][key] for key in row['ryplus']])
            gallery = np.stack([banks[name][key] for key in gallery_keys])
            seq = np.stack([banks[name][key] for key in row['series']])
            retrieved = retrieval_scores_tie_aware(query, [row['id']] * len(query), gallery, ids)
            rows[name].append(dict(
                id=row['category'] + '/' + row['id'],
                map=float(retrieved['mAP']),
                distance=float((1 - (seq[1:] * seq[:-1]).sum(1)).mean()),
            ))
    return rows


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def development(heads):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    def flat(rows):
        return [int(index) for row in rows for index in row]

    needed = sorted(set(flat(lock['fit_indices']) + flat(lock['cat_indices']) + flat(lock['pose_indices'])))
    if max(needed) >= len(lock['abo']):
        raise SystemExit('development index falls outside the ABO block')
    banks = {name: np.full((len(lock['abo']), 768), np.nan, dtype=np.float32) for name in NAMES}
    for start in range(0, len(needed), 32):
        index = needed[start:start + 32]
        valid = torch.from_numpy(np.asarray(mask[index]).copy()).cuda()
        got = heads.features(torch.from_numpy(np.asarray(rgb[index]).copy()).cuda())
        for name in NAMES:
            banks[name][index] = pooled(got[name], valid).cpu().numpy()
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])
    catalog = json.loads((ROOT / 'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    passed = {row['spin_id']: set(row['passed']) for row in catalog}
    report = {}
    for name in NAMES:
        values = banks[name]
        means = unit(np.stack([values[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
        flags = family_flags(labels, fit_labels, means, values[lock['cat_indices']].astype('d'))
        category = float(np.mean([flags['category'][labels == c].mean() for c in np.unique(labels)]))
        z = unit(np.asarray(values[np.array(lock['pose_indices'])], dtype=np.float64))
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
        report[name] = dict(macro_category=category, pose_mae=float(np.mean(errors)), identity_ap_90=float(np.mean(aps)))
    return report


def decide(rows, abo, reference):
    frozen = {row['id']: row for row in reference['frozen']}
    control = {row['id']: row for row in reference['control']}
    summary = {}
    for name in NAMES:
        distance = np.array([row['distance'] - frozen[row['id']]['distance'] for row in rows[name]])
        retrieval = np.array([row['map'] - control[row['id']]['map'] for row in rows[name]])
        core = dict(
            distance_vs_frozen=bootstrap(distance),
            map_vs_control=bootstrap(retrieval),
        )
        core_pass = core['distance_vs_frozen']['ci95'][1] < 0 and core['distance_vs_frozen']['delta'] < 0 and (
            core['map_vs_control']['delta'] >= 0 and core['map_vs_control']['ci95'][0] > -0.005)
        preservation = dict(
            category=abo[name]['macro_category'] >= FROZEN_CATEGORY - 0.01,
            identity_90=abo[name]['identity_ap_90'] >= FROZEN_IDENTITY - 0.005,
        )
        summary[name] = dict(
            toybox_distance=float(np.mean([row['distance'] for row in rows[name]])),
            toybox_map=float(np.mean([row['map'] for row in rows[name]])),
            abo=abo[name],
            contrasts=core,
            core_pass=bool(core_pass),
            preservation_pass=bool(all(preservation.values())),
            passed=bool(core_pass and all(preservation.values())),
            preservation=preservation,
        )
    return summary


def main():
    protocol = locked()
    if protocol['evaluation']['excluded'] != 'the 73 held-out objects':
        raise SystemExit('evaluation set drifted')
    reference = json.loads((PRIOR / 'toybox.json').read_text())['objects']
    heads = Heads()
    with torch.inference_mode():
        rows = toybox(heads)
        abo = development(heads)
    summary = decide(rows, abo, reference)
    summary['stop_further_training'] = not any(summary[name]['core_pass'] for name in NAMES)
    summary['not_for_selection'] = True
    (OUT / 'results.json').write_text(json.dumps(dict(summary=summary, objects=rows), indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
