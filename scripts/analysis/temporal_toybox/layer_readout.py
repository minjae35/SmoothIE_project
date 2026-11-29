"""Read each transformer block of the existing temporal checkpoints. Does not train."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/temporal_toybox')]
from eval_smooth_representation_main import family_flags
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.models.smoothie import normalize_uint8
from surface import Model, pooled
import dev_eval

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/layer_readout'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
NAMES = ('frozen', 'control', 'smooth')
ADAPTED = ('block8', 'block9', 'block10', 'block11', 'final')
PUBLISHED = json.loads((PRIOR / 'toybox.json').read_text())['summary']


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    return json.loads(blob)


def bootstrap(values):
    values = np.asarray(values, dtype=np.float64)
    draw = values[np.random.default_rng(0).integers(0, len(values), size=(10000, len(values)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(mean=float(values.mean()), ci95=[float(low), float(high)])


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def spearman(left, right):
    rank_left = np.argsort(np.argsort(left))
    rank_right = np.argsort(np.argsort(right))
    if rank_left.std() == 0 or rank_right.std() == 0:
        return np.nan
    return float(np.corrcoef(rank_left, rank_right)[0, 1])


class Reader:
    def __init__(self):
        self.model = Model()
        backbone = self.model.bb
        frozen_tail = copy.deepcopy(backbone.blocks[8:])
        for block in frozen_tail:
            block.attn.qkv = block.attn.qkv.qkv
        self.tails = {'frozen': frozen_tail}
        self.adapters = {}
        for name in ('control', 'smooth'):
            state = torch.load(PRIOR / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
            if state['step'] != 4000 or state['seed'] != 0:
                raise SystemExit(f'{name} is not the locked seed-0 checkpoint')
            self.model.net.load_lora_state(state['model'])
            self.tails[name] = copy.deepcopy(backbone.blocks[8:])
            self.adapters[name] = adapter_size(state['model'])

    def layers(self, rgb, valid):
        backbone = self.model.bb
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = backbone.prepare_tokens_with_masks(normalize_uint8(rgb.permute(0, 3, 1, 2), 'cuda'))
            prefix = {}
            for index, block in enumerate(backbone.blocks[:8]):
                hidden = block(hidden)
                prefix[f'block{index}'] = pooled(hidden[:, 1:].float(), valid)
            shared = hidden
            out = {}
            for name, tail in self.tails.items():
                tokens = shared
                packed = {}
                for index, block in enumerate(tail):
                    tokens = block(tokens)
                    packed[f'block{8 + index}'] = pooled(tokens[:, 1:].float(), valid)
                packed['final'] = pooled(backbone.norm(tokens)[:, 1:].float(), valid)
                out[name] = {key: value.detach().float().cpu().numpy() for key, value in packed.items()}
            prefix = {key: value.detach().float().cpu().numpy() for key, value in prefix.items()}
        return {name: prefix | packed for name, packed in out.items()}


def adapter_size(state):
    sizes = {}
    for block in range(4):
        scale = 1.0
        q = state[f'{block}.q_B.weight'].float() @ state[f'{block}.q_A.weight'].float()
        v = state[f'{block}.v_B.weight'].float() @ state[f'{block}.v_A.weight'].float()
        sizes[f'block{8 + block}'] = float(torch.linalg.vector_norm(torch.stack((q, v)) * scale))
    return sizes


def toybox_paths():
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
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
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    return data, queries, unique, cache


def encode_toybox(reader):
    _data, _queries, unique, cache = toybox_paths()
    banks = {name: [] for name in NAMES}
    for start in range(0, len(unique), 32):
        images = []
        for name in unique[start:start + 32]:
            with Image.open(cache / Path(name).name) as im:
                images.append(np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        valid = torch.ones(len(images), 24, 24, device='cuda')
        got = reader.layers(torch.from_numpy(np.stack(images)).cuda(), valid)
        for name in NAMES:
            banks[name].append(got[name])
    merged = {}
    for name in NAMES:
        keys = banks[name][0]
        merged[name] = {key: np.concatenate([part[key] for part in banks[name]]) for key in keys}
    return unique, merged


def score_toybox(unique, banks):
    data, queries, _unique, _cache = toybox_paths()
    lookup = {name: index for index, name in enumerate(unique)}
    layers = list(banks['frozen'])
    report = {layer: {} for layer in layers}
    per_object = {layer: {name: [] for name in NAMES} for layer in layers}
    for layer in layers:
        for row in queries:
            peers = [item for item in queries if item['category'] == row['category']]
            gallery_index = [lookup[key] for item in peers for key in item['rxplus']]
            ids = [item['id'] for item in peers for _ in item['rxplus']]
            series_index = [lookup[key] for key in row['series']]
            query_index = [lookup[key] for key in row['ryplus']]
            for name in NAMES:
                values = banks[name][layer]
                query = values[query_index]
                gallery = values[gallery_index]
                seq = values[series_index]
                retrieved = retrieval_scores_tie_aware(query, [row['id']] * len(query), gallery, ids)
                per_object[layer][name].append(dict(
                    id=row['category'] + '/' + row['id'],
                    map=float(retrieved['mAP']),
                    adjacent=float((1 - (seq[1:] * seq[:-1]).sum(1)).mean()),
                    lag4=float((1 - (seq[4:] * seq[:-4]).sum(1)).mean()),
                ))
        for name in NAMES:
            rows = per_object[layer][name]
            report[layer][name] = dict(
                adjacent=float(np.mean([row['adjacent'] for row in rows])),
                lag4=float(np.mean([row['lag4'] for row in rows])),
                map=float(np.mean([row['map'] for row in rows])),
            )
    return report, per_object


def encode_abo(reader):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    if len(rgb) < len(lock['abo']):
        raise SystemExit('ABO images are shorter than the development lock')
    count = len(lock['abo'])
    sample = reader.layers(torch.from_numpy(np.asarray(rgb[:1]).copy()).cuda(),
                           torch.from_numpy(np.asarray(mask[:1]).copy()).cuda())
    layers = list(sample['frozen'])
    banks = {name: {layer: np.lib.format.open_memmap(
        f'/dev/shm/layer_readout_{name}_{layer}.npy', mode='w+', dtype=np.float32, shape=(count, 768))
        for layer in layers} for name in NAMES}
    for start in range(0, count, 32):
        stop = min(start + 32, count)
        index = slice(start, stop)
        valid = torch.from_numpy(np.asarray(mask[index]).copy()).cuda()
        got = reader.layers(torch.from_numpy(np.asarray(rgb[index]).copy()).cuda(), valid)
        for name in NAMES:
            for layer in layers:
                banks[name][layer][index] = got[name][layer]
        if start % 640 == 0:
            print(f'abo {start}/{count}', flush=True)
    for name in NAMES:
        for layer in layers:
            banks[name][layer].flush()
    return lock, banks


def score_abo(lock, banks):
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])
    catalog = json.loads((ROOT / 'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    passed = {row['spin_id']: set(row['passed']) for row in catalog}
    layers = list(banks['frozen'])
    report = {}
    paired = {}
    for layer in layers:
        report[layer] = {}
        paired[layer] = {}
        frozen_pose = None
        frozen_identity = None
        for name in NAMES:
            values = banks[name][layer]
            means = unit(np.stack([np.asarray(values[idx], dtype=np.float64).mean(0) for idx in lock['fit_indices']]))
            cat_values = np.asarray(values[np.array(lock['cat_indices'])], dtype=np.float64)
            flags = family_flags(labels, fit_labels, means, cat_values)
            category = float(np.mean([flags['category'][labels == group].mean() for group in np.unique(labels)]))
            pose_index = np.array(lock['pose_indices'])
            spins = unit(np.asarray(values[pose_index], dtype=np.float64))
            errors = []
            for index, row in enumerate(lock['pose_rows']):
                ok = passed[row['spin_id']]
                gallery = [angle for angle in range(0, 72, 6) if angle in ok]
                queries = [angle for angle in range(0, 72, 2)
                           if angle % 6 and angle in ok and angle - angle % 6 in gallery
                           and (angle - angle % 6 + 6) % 72 in gallery]
                if not queries:
                    continue
                chosen = np.array(gallery)[(spins[index, queries] @ spins[index, gallery].T).argmax(1)]
                delta = np.abs(chosen - np.array(queries))
                errors.append(float(5 * np.minimum(delta, 72 - delta).mean()))
            shifted = np.roll(spins, -18, axis=1)
            per_spin = []
            for start in range(72):
                sims = spins[:, start] @ shifted[:, start].T
                positive = np.diag(sims)
                off = sims.copy()
                np.fill_diagonal(off, -2)
                ahead = (off >= positive[:, None] - 1e-5).sum(1)
                per_spin.append(1 / (ahead + 1))
            identity = np.mean(per_spin, axis=0)
            links = []
            for spin in spins:
                gap, feature = [], []
                for left in range(72):
                    for right in range(left + 1, 72):
                        gap.append(min(right - left, 72 - (right - left)))
                        feature.append(1 - float(np.dot(spin[left], spin[right])))
                links.append(spearman(np.array(gap), np.array(feature)))
            report[layer][name] = dict(
                category=category,
                pose_mae=float(np.mean(errors)),
                identity_ap_90=float(np.mean(identity)),
                viewpoint_link=float(np.nanmean(links)),
            )
            if name == 'frozen':
                frozen_pose = np.array(errors)
                frozen_identity = identity
            else:
                paired[layer][name] = dict(
                    pose_mae=bootstrap(np.array(errors) - frozen_pose),
                    identity_ap_90=bootstrap(identity - frozen_identity),
                )
    return report, paired


def contrasts(per_object):
    out = {}
    for layer, models in per_object.items():
        frozen = {row['id']: row for row in models['frozen']}
        out[layer] = {}
        for name in ('control', 'smooth'):
            out[layer][name] = {}
            for key in ('adjacent', 'lag4', 'map'):
                delta = [row[key] - frozen[row['id']][key] for row in models[name]]
                out[layer][name][key] = bootstrap(delta)
    return out


def judge(toy_contrast, abo):
    found = []
    for layer in ADAPTED:
        for name in ('control', 'smooth'):
            distance = toy_contrast[layer][name]['adjacent']
            retrieval = toy_contrast[layer][name]['map']
            category_ok = abo[layer][name]['category'] >= abo[layer]['frozen']['category'] - 0.01
            identity_ok = abo[layer][name]['identity_ap_90'] >= abo[layer]['frozen']['identity_ap_90'] - 0.005
            passed = distance['ci95'][1] < 0 and retrieval['ci95'][0] > 0 and category_ok and identity_ok
            if passed:
                found.append(dict(layer=layer, model=name))
    return found


def check_published(summary):
    for name, key in (('frozen', 'frozen'), ('control', 'control'), ('smooth', 'smooth')):
        distance = abs(summary['final'][name]['adjacent'] - PUBLISHED['distance'][key])
        rank = abs(summary['final'][name]['map'] - PUBLISHED['map'][key])
        if distance > 1e-3 or rank > 1e-3:
            raise SystemExit(f'final {name} does not match the published readout: {distance}, {rank}')


def cleanup(banks):
    for models in banks.values():
        for array in models.values():
            path = Path(array.filename)
            del array
            path.unlink(missing_ok=True)


def main():
    locked()
    reader = Reader()
    _unique, toy_banks = encode_toybox(reader)
    toy_summary, per_object = score_toybox(_unique, toy_banks)
    check_published(toy_summary)
    print('final layer matches the published readout', flush=True)
    lock, abo_banks = encode_abo(reader)
    abo_summary, abo_paired = score_abo(lock, abo_banks)
    cleanup(abo_banks)
    toy_contrast = contrasts(per_object)
    evidence = judge(toy_contrast, abo_summary)
    damage = {}
    for name in ('control', 'smooth'):
        damage[name] = next((layer for layer in ('block8', 'block9', 'block10', 'block11', 'final')
                             if toy_contrast[layer][name]['adjacent']['ci95'][0] > 0), None)
    report = dict(
        adapters=reader.adapters,
        toybox=toy_summary,
        toybox_contrast=toy_contrast,
        abo=abo_summary,
        abo_contrast=abo_paired,
        damage_onset=damage,
        evidence=evidence,
        new_principle=bool(evidence),
    )
    (OUT / 'probe.json').write_text(json.dumps(report))
    print(json.dumps(dict(damage_onset=damage, evidence=evidence, adapters=reader.adapters), indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
