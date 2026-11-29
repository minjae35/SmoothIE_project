"""Development readouts for the shared and independent shift arms.

Does not read the 73 held-out objects or ALOI. Gates are the locked protocol.
"""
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
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/shift_relation'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/temporal_toybox')]
from cache_anchor_motion import retrieval_by_object
from eval_smooth_representation_main import family_flags
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from smoothie.metrics.trajectory import log_speed_jerk, window_scores
from surface import Model, pooled
import dev_eval

NAMES = ('frozen', 'shared', 'independent')
SHIFTS = ((3, 0), (-3, 0), (0, 3), (0, -3))


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    protocol = json.loads(blob)
    if protocol['evaluation']['excluded'] != 'the 73 held-out objects':
        raise SystemExit('evaluation set drifted')
    return protocol


def shift_white(image, dx, dy):
    out = np.full_like(image, 255)
    height, width = image.shape[:2]
    out[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)] = image[
        max(0, -dy):min(height, height - dy), max(0, -dx):min(width, width - dx)]
    return out


def bootstrap(diff):
    draw = diff[np.random.default_rng(0).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(delta=float(diff.mean()), ci95=[float(low), float(high)])


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        for name in NAMES:
            if name != 'frozen':
                state = torch.load(OUT / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
                if state['step'] != 4000 or state['seed'] != 0 or state['lambda_smooth'] != 0.0:
                    raise SystemExit(f'{name} is not the locked run')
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


def load_resized(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR), dtype=np.uint8)


def encode_images(heads, images):
    banks = {name: [] for name in NAMES}
    for start in range(0, len(images), 32):
        got = heads.features(torch.from_numpy(np.stack(images[start:start + 32])).cuda())
        mask = torch.ones(len(images[start:start + 32]), 24, 24, device='cuda')
        for name in NAMES:
            banks[name].append(pooled(got[name], mask).cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in banks.items()}


def toybox(heads):
    data = json.loads((ROOT / 'outputs/smoothie_analysis/toybox_external/manifest.json').read_text())
    cache = ROOT / 'outputs/smoothie_analysis/toybox_external/png'
    held = json.loads((ROOT / 'outputs/smoothie_analysis/temporal_toybox_heldout/protocol.json').read_text())
    banned = {(row['category'], str(row['id'])) for row in held['objects']}
    queries = [row for row in data['rows'] if row['role'] == 'query']
    if len(queries) != 72:
        raise SystemExit(f'expected the existing 72 queries, found {len(queries)}')
    if {(row['category'], str(row['id'])) for row in data['rows']} & banned:
        raise SystemExit('development manifest overlaps the 73 held-out objects')
    names = []
    for row in data['rows']:
        names.extend(row['rxplus'])
        if row['role'] == 'query':
            names.extend(row['ryplus'])
            names.extend(row['series'])
    unique = list(dict.fromkeys(names))
    encoded = encode_images(heads, [load_resized(cache / Path(name).name) for name in unique])
    banks = {name: dict(zip(unique, encoded[name], strict=True)) for name in NAMES}
    rows = {name: [] for name in NAMES}
    translation = {name: [] for name in NAMES}
    series_images = []
    series_keys = []
    for row in queries:
        for key in row['series']:
            series_keys.append(key)
            series_images.append(load_resized(cache / Path(key).name))
    shifted = {shift: encode_images(heads, [shift_white(image, *shift) for image in series_images]) for shift in SHIFTS}
    for row in queries:
        peers = [item for item in queries if item['category'] == row['category']]
        gallery_keys = [key for item in peers for key in item['rxplus']]
        ids = [item['id'] for item in peers for _ in item['rxplus']]
        for name in NAMES:
            query = np.stack([banks[name][key] for key in row['ryplus']])
            gallery = np.stack([banks[name][key] for key in gallery_keys])
            seq = np.stack([banks[name][key] for key in row['series']])
            retrieved = retrieval_scores_tie_aware(query, [row['id']] * len(query), gallery, ids)
            jerks = []
            for index in range(3):
                value = log_speed_jerk(seq[index:index + 5])
                if value is not None and window_scores(seq[index:index + 5]) is not None:
                    jerks.append(value)
            rows[name].append(dict(
                id=row['category'] + '/' + row['id'],
                map=float(retrieved['mAP']),
                distance=float((1 - (seq[1:] * seq[:-1]).sum(1)).mean()),
                jerk=float(np.mean(jerks)) if jerks else None,
            ))
            original = np.stack([banks[name][key] for key in row['series']])
            gaps = []
            for shift in SHIFTS:
                moved = shifted[shift][name][[series_keys.index(key) for key in row['series']]]
                gaps.append(float((1 - (original * moved).sum(1)).mean()))
            translation[name].append(dict(id=rows[name][-1]['id'], distance=float(np.mean(gaps))))
    return rows, translation


def development(heads, floors):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')

    def flat(rows):
        return [int(index) for row in rows for index in row]

    needed = sorted(set(flat(lock['fit_indices']) + flat(lock['cat_indices']) + flat(lock['pose_indices'])
                        + list(range(len(lock['abo']), len(lock['abo']) + len(lock['core'])))))
    banks = {name: {} for name in NAMES}
    for start in range(0, len(needed), 32):
        index = needed[start:start + 32]
        valid = torch.from_numpy(np.asarray(mask[index]).copy()).cuda()
        got = heads.features(torch.from_numpy(np.asarray(rgb[index]).copy()).cuda())
        pooled_now = {name: pooled(got[name], valid).cpu().numpy() for name in NAMES}
        for offset, item in enumerate(index):
            for name in NAMES:
                banks[name][item] = pooled_now[name][offset]
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])
    catalog = json.loads((ROOT / 'outputs/smoothie_train/pair_catalog.json').read_text())['spins']
    passed = {row['spin_id']: set(row['passed']) for row in catalog}
    report = {}
    for name in NAMES:
        values = banks[name]
        means = unit(np.stack([np.mean([values[int(i)] for i in idx], axis=0) for idx in lock['fit_indices']]))
        query = np.stack([[values[int(i)] for i in idx] for idx in lock['cat_indices']]).astype('d')
        flags = family_flags(labels, fit_labels, means.astype('d'), query)
        category = float(np.mean([flags['category'][labels == c].mean() for c in np.unique(labels)]))
        pose_index = np.array(lock['pose_indices'])
        z = unit(np.stack([[values[int(i)] for i in row] for row in pose_index]).astype('d'))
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
        core_values = np.stack([values[index] for index in range(len(lock['abo']), len(lock['abo']) + len(lock['core']))])
        retrieval = retrieval_by_object(dict(zip((row['frame'] for row in lock['core']), core_values, strict=True)), lock['core'])
        report[name] = dict(
            macro_category=category,
            pose_mae=float(np.mean(errors)),
            identity_ap_90=float(np.mean(aps)),
            core_map=float(np.mean([row['mAP'] for row in retrieval.values()])),
        )
    frozen = report['frozen']
    if abs(frozen['macro_category'] - floors['frozen_category']) > 1e-3:
        raise SystemExit(f"frozen category {frozen['macro_category']} does not match the stored readout")
    if abs(frozen['pose_mae'] - floors['frozen_pose']) > 1e-3:
        raise SystemExit(f"frozen pose {frozen['pose_mae']} does not match the stored readout")
    if abs(frozen['identity_ap_90'] - floors['frozen_identity']) > 1e-3:
        raise SystemExit(f"frozen identity {frozen['identity_ap_90']} does not match the stored readout")
    if abs(frozen['core_map'] - floors['frozen_core_map']) > 1e-3:
        raise SystemExit(f"frozen CORe50 {frozen['core_map']} does not match the stored readout")
    return report


def decide(protocol, rows, translation, abo):
    floors = protocol['floors']
    frozen_distance = np.array([row['distance'] for row in rows['frozen']])
    if abs(float(frozen_distance.mean()) - floors['frozen_toybox_distance']) > 1e-3:
        raise SystemExit('frozen Toybox distance does not match the stored readout')
    shared_distance = np.array([row['distance'] for row in rows['shared']])
    viewpoint = bootstrap(shared_distance - frozen_distance)
    shared_map = np.array([row['map'] for row in rows['shared']])
    independent_map = np.array([row['map'] for row in rows['independent']])
    downstream = bootstrap(shared_map - independent_map)
    shared_shift = np.array([row['distance'] for row in translation['shared']])
    independent_shift = np.array([row['distance'] for row in translation['independent']])
    frozen_shift = np.array([row['distance'] for row in translation['frozen']])
    versus_independent = bootstrap(shared_shift - independent_shift)
    versus_frozen = bootstrap(shared_shift - frozen_shift)
    viewpoint_pass = viewpoint['ci95'][1] < 0
    downstream_pass = downstream['delta'] >= 0.005 and downstream['ci95'][0] > 0
    preservation = dict(
        category=abo['shared']['macro_category'] >= floors['frozen_category'] - 0.01,
        identity_90=abo['shared']['identity_ap_90'] >= floors['frozen_identity'] - 0.005,
        pose=abo['shared']['pose_mae'] <= floors['frozen_pose'] + 0.5,
        core50=abo['shared']['core_map'] >= floors['frozen_core_map'] - 0.005,
    )
    distinction_pass = versus_independent['ci95'][1] >= 0
    reason = None
    if versus_frozen['ci95'][1] < 0 and not viewpoint_pass:
        reason = 'shift_invariance_without_viewpoint_smoothness'
    elif viewpoint_pass and not distinction_pass:
        reason = 'viewpoint_gain_not_separated_from_extra_shift_invariance'
    passed = bool(viewpoint_pass and downstream_pass and all(preservation.values()) and distinction_pass and reason is None)
    return dict(
        passed=passed,
        stop_further_training=not passed,
        viewpoint_pass=bool(viewpoint_pass),
        downstream_pass=bool(downstream_pass),
        preservation_pass=bool(all(preservation.values())),
        distinction_pass=bool(distinction_pass),
        reason=reason,
        viewpoint_vs_frozen=viewpoint,
        map_vs_independent=downstream,
        translation_vs_independent=versus_independent,
        translation_vs_frozen=versus_frozen,
        preservation=preservation,
        means=dict(
            distance={name: float(np.mean([row['distance'] for row in rows[name]])) for name in NAMES},
            map={name: float(np.mean([row['map'] for row in rows[name]])) for name in NAMES},
            jerk={name: float(np.mean([row['jerk'] for row in rows[name]])) for name in NAMES},
            translation={name: float(np.mean([row['distance'] for row in translation[name]])) for name in NAMES},
        ),
        abo=abo,
    )


def main():
    protocol = locked()
    heads = Heads()
    with torch.inference_mode():
        rows, translation = toybox(heads)
        abo = development(heads, protocol['floors'])
    summary = decide(protocol, rows, translation, abo)
    summary['not_for_selection'] = True
    summary['excluded'] = 'the 73 held-out objects'
    (OUT / 'results.json').write_text(json.dumps(dict(summary=summary, objects=rows, translation=translation), indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
