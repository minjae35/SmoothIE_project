"""CORe50 development recognition stability. The protocol hash is checked before any score."""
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
from cache_anchor_motion import retrieval_by_object
from smoothie.data.core50 import assert_development, development_protocol
from surface import Model, pooled

OUT = ROOT / 'outputs/smoothie_analysis/core50_recognition_stability'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
LOCK = json.loads((ROOT / 'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
NAMES = ('frozen', 'control', 'smooth', 'nonlocal')
TIE = 1e-5
WINDOW = 7
SEED = 0


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    protocol = development_protocol()
    assert_development(protocol)
    return json.loads(blob)


def frame_index(row):
    return int(row['frame'].rsplit('_', 1)[1])


def normalize(features):
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norm, 1e-12)


def bootstrap(diff):
    diff = np.asarray(diff, dtype=np.float64)
    if len(diff) == 0:
        return dict(delta=None, ci95=[None, None], n=0)
    draw = diff[np.random.default_rng(SEED).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(delta=float(diff.mean()), ci95=[float(low), float(high)], n=int(len(diff)))


def encode_nonlocal(rows):
    path = OUT / 'weak_nonlocal.npy'
    done = OUT / 'weak_nonlocal.done'
    if done.exists():
        stored = np.load(path)
        if stored.shape == (len(rows), 768):
            return stored
    model = Model()
    state = torch.load(PRIOR / 'matched/weak_nonlocal/checkpoint.pt', map_location='cpu', weights_only=False)
    if state['step'] != 4000 or state['seed'] != 0:
        raise SystemExit('weak nonlocal is not the locked 4000-step seed-0 run')
    model.net.load_lora_state(state['model'])
    tail = __import__('copy').deepcopy(model.bb.blocks[8:])
    bank = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(rows), 768))
    for start in range(0, len(rows), 32):
        images = []
        for row in rows[start:start + 32]:
            with Image.open(row['path']) as image:
                images.append(np.asarray(image.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        rgb = torch.from_numpy(np.stack(images)).cuda()
        bb = model.bb
        norm = __import__('smoothie.models.smoothie', fromlist=['normalize_uint8']).normalize_uint8
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = bb.prepare_tokens_with_masks(norm(rgb.permute(0, 3, 1, 2), 'cuda'))
            for block in bb.blocks[:8]:
                hidden = block(hidden)
            tokens = hidden
            for block in tail:
                tokens = block(tokens)
            patches = bb.norm(tokens)[:, 1:].float()
            patches = torch.nn.functional.normalize(patches, dim=-1)
            bank[start:start + len(images)] = pooled(patches, torch.ones(len(images), 24, 24, device='cuda')).cpu().numpy()
        print(json.dumps(dict(encoded=start + len(images), total=len(rows))), flush=True)
    bank.flush()
    done.write_text('ok')
    return np.array(bank)


def hits_and_margins(query, gallery, gallery_ids, object_id):
    query = normalize(query)
    gallery = normalize(gallery)
    relevant = gallery_ids == object_id
    if not relevant.any() or relevant.all():
        raise RuntimeError('gallery must contain the object and another object')
    scores = query @ gallery.T
    top = scores.max(axis=1)
    near = scores >= top[:, None] - TIE
    correct = np.all(relevant[None, :] | ~near, axis=1)
    positive = scores[:, relevant].max(axis=1)
    negative = scores[:, ~relevant].max(axis=1)
    return correct, positive - negative


def consecutive(group):
    order = sorted(range(len(group)), key=lambda index: frame_index(group[index]))
    indexes = [frame_index(group[index]) for index in order]
    pairs = [pos for pos in range(len(order) - 1) if indexes[pos + 1] - indexes[pos] == 1]
    windows = []
    for pos in range(len(order) - WINDOW + 1):
        span = indexes[pos:pos + WINDOW]
        if all(span[step + 1] - span[step] == 1 for step in range(WINDOW - 1)):
            windows.append(pos)
    return order, pairs, windows


def rate(flags):
    flags = np.asarray(flags, dtype=np.float64)
    if len(flags) == 0:
        return None
    return float(flags.mean())


def object_value(sessions):
    present = [value for value in sessions.values() if value is not None]
    if not present:
        return None
    return float(np.mean(present))


def main():
    locked()
    rows = LOCK['core']
    if len(LOCK['abo']) != 73210 or len(rows) != 13491:
        raise SystemExit('development lock no longer matches the cached feature layout')
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault((row['object_id'], int(row['session'])), []).append(index)
    banks = {}
    for name in ('frozen', 'control', 'smooth'):
        stored = np.load(PRIOR / f'{name}_pooled.npy', mmap_mode='r')
        banks[name] = np.array(stored[len(LOCK['abo']):len(LOCK['abo']) + len(rows)], dtype=np.float32)
    banks['nonlocal'] = encode_nonlocal(rows).astype(np.float32)
    table = {row['frame']: index for index, row in enumerate(rows)}
    feature_dicts = {name: {row['frame']: banks[name][index] for index, row in enumerate(rows)} for name in NAMES}
    reproduced = {}
    stored_map = json.loads((PRIOR / 'development.json').read_text())
    for name in NAMES:
        per_object = retrieval_by_object(feature_dicts[name], rows)
        reproduced[name] = float(np.mean([row['mAP'] for row in per_object.values()]))
    for name in ('frozen', 'control', 'smooth'):
        if abs(reproduced[name] - float(stored_map[name]['core_map'])) > 1e-4:
            payload = dict(status='protocol_mismatch', reproduced=reproduced,
                           stored={name: stored_map[name]['core_map'] for name in ('frozen', 'control', 'smooth')})
            (OUT / 'results.json').write_text(json.dumps(payload, indent=1))
            raise SystemExit('stored CORe50 mAP did not match this gallery rule')
    prepared = {name: {} for name in NAMES}
    for (object_id, session), indexes in groups.items():
        if session not in (4, 6):
            continue
        members = [row for row in rows if row['session'] == 2 and row['category'] == rows[indexes[0]]['category']]
        gallery_ids = np.array([row['object_id'] for row in members])
        order, pairs, windows = consecutive([rows[index] for index in indexes])
        ordered = [indexes[pos] for pos in order]
        for name in NAMES:
            query = normalize(banks[name][ordered])
            gallery_bank = normalize(np.stack([banks[name][table[row['frame']]] for row in members]))
            correct, margin = hits_and_margins(query, gallery_bank, gallery_ids, object_id)
            distance = np.array([1.0 - float(np.dot(query[pos], query[pos + 1])) for pos in pairs], dtype=np.float64)
            prepared[name][(object_id, session)] = dict(
                correct=correct, margin=margin, pairs=pairs, windows=windows, distance=distance)
    common = {}
    for key, row in prepared['frozen'].items():
        common[key] = np.logical_and.reduce([prepared[name][key]['correct'] for name in NAMES])
    objects = sorted({object_id for object_id, _session in common})
    summary = {name: {} for name in NAMES}
    per_object = {name: {} for name in NAMES}
    for name in NAMES:
        collected = {key: {} for key in (
            'accuracy', 'margin', 'distance', 'flip_all', 'flip_common', 'window_all', 'window_common',
            'margin_common', 'distance_common')}
        counts = {object_id: {} for object_id in objects}
        for object_id in objects:
            for session in (4, 6):
                row = prepared[name][(object_id, session)]
                shared = common[(object_id, session)]
                pair_flags = []
                common_flags = []
                common_distances = []
                for offset, pos in enumerate(row['pairs']):
                    if row['correct'][pos]:
                        pair_flags.append(not row['correct'][pos + 1])
                    if shared[pos]:
                        common_flags.append(not row['correct'][pos + 1])
                        common_distances.append(row['distance'][offset])
                window_flags = [bool(row['correct'][pos:pos + WINDOW].all()) for pos in row['windows']]
                common_windows = [bool(row['correct'][pos:pos + WINDOW].all()) for pos in row['windows'] if shared[pos]]
                collected['accuracy'][object_id] = collected['accuracy'].get(object_id, {})
                # filled below per session via temporary dicts
                counts[object_id][session] = dict(
                    frames=int(len(row['correct'])),
                    pairs=int(len(row['pairs'])),
                    windows=int(len(row['windows'])),
                    correct_starts=int(sum(row['correct'][pos] for pos in row['pairs'])),
                    common_starts=int(sum(bool(shared[pos]) for pos in row['pairs'])),
                    common_windows=int(len(common_windows)),
                )
                session_rows = dict(
                    accuracy=rate(row['correct']),
                    margin=rate(row['margin']),
                    distance=rate(row['distance']),
                    flip_all=rate(pair_flags),
                    flip_common=rate(common_flags),
                    window_all=rate(window_flags),
                    window_common=rate(common_windows),
                    margin_common=rate(row['margin'][shared]) if shared.any() else None,
                    distance_common=rate(common_distances),
                )
                for key, value in session_rows.items():
                    collected[key].setdefault(object_id, {})[session] = value
        for key, by_object in collected.items():
            values = []
            named = {}
            for object_id in objects:
                value = object_value(by_object.get(object_id, {}))
                named[object_id] = value
                if value is not None:
                    values.append(value)
            summary[name][key] = None if not values else float(np.mean(values))
            per_object[name][key] = named
        per_object[name]['counts'] = counts
    contrasts = {}
    for metric in ('accuracy', 'margin', 'flip_all', 'flip_common', 'window_all', 'window_common', 'margin_common'):
        for left, right in (('smooth', 'frozen'), ('smooth', 'control'), ('smooth', 'nonlocal'), ('control', 'nonlocal')):
            paired = []
            for object_id in objects:
                a = per_object[left][metric][object_id]
                b = per_object[right][metric][object_id]
                if a is not None and b is not None:
                    paired.append(a - b)
            contrasts[f'{left}_minus_{right}_{metric}'] = bootstrap(paired)
    map_objects = {}
    for name in NAMES:
        per = retrieval_by_object(feature_dicts[name], rows)
        map_objects[name] = {object_id: float(per[object_id]['mAP']) for object_id in objects}
    for left, right in (('smooth', 'frozen'), ('smooth', 'control'), ('smooth', 'nonlocal')):
        contrasts[f'{left}_minus_{right}_map'] = bootstrap([
            map_objects[left][object_id] - map_objects[right][object_id] for object_id in objects])
    common_objects = sum(1 for object_id in objects if per_object['smooth']['flip_common'][object_id] is not None)
    window_objects = sum(1 for object_id in objects if per_object['smooth']['window_common'][object_id] is not None)
    identified = common_objects >= 10 and window_objects >= 10

    def keeps(metric):
        frozen = contrasts[f'smooth_minus_frozen_{metric}']
        control = contrasts[f'smooth_minus_control_{metric}']
        point = summary['smooth'][metric] if metric != 'map' else reproduced['smooth']
        frozen_point = summary['frozen'][metric] if metric != 'map' else reproduced['frozen']
        control_point = summary['control'][metric] if metric != 'map' else reproduced['control']
        return (
            point >= frozen_point - 0.005 and point >= control_point - 0.005
            and frozen['ci95'][1] >= 0 and control['ci95'][1] >= 0)

    def flipped(row):
        if row['delta'] is None:
            return row
        return dict(delta=-row['delta'], ci95=[-row['ci95'][1], -row['ci95'][0]], n=row['n'])

    def improves(metric, sign):
        control = contrasts[f'smooth_minus_control_{metric}']
        other = contrasts[f'smooth_minus_nonlocal_{metric}']
        if sign < 0:
            control, other = flipped(control), flipped(other)
        if control['delta'] is None or other['delta'] is None:
            return False
        return control['delta'] >= 0.01 and other['delta'] >= 0.01 and control['ci95'][0] > 0 and other['ci95'][0] > 0

    preservation = keeps('accuracy') and keeps('map')
    margin_ok = (
        summary['smooth']['margin'] >= summary['frozen']['margin'] - 0.005
        and contrasts['smooth_minus_frozen_margin']['ci95'][1] >= 0)
    stability = improves('flip_common', -1) and improves('window_common', +1)
    supported = bool(identified and preservation and margin_ok and stability)
    payload = dict(
        status='scored',
        identified=bool(identified),
        common_objects=int(common_objects),
        window_objects=int(window_objects),
        preservation_pass=bool(preservation),
        margin_pass=bool(margin_ok),
        stability_pass=bool(stability),
        supported=supported,
        reproduced_map=reproduced,
        stored_map={name: stored_map[name]['core_map'] for name in ('frozen', 'control', 'smooth')},
        means=summary,
        contrasts=contrasts,
        objects=per_object,
        map_objects=map_objects,
        not_an_independent_final_evaluation=True,
    )
    (OUT / 'results.json').write_text(json.dumps(payload, indent=1))
    print(json.dumps(dict(
        identified=payload['identified'], supported=payload['supported'],
        preservation_pass=payload['preservation_pass'], margin_pass=payload['margin_pass'],
        stability_pass=payload['stability_pass'], means={
            name: {key: summary[name][key] for key in ('accuracy', 'flip_common', 'window_common', 'margin', 'distance')}
            for name in NAMES}, map=reproduced), indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
