"""Frozen 5-crop average on the existing development protocol.

The crop geometry is written to protocol.json before any 5-crop score.
Frozen, the 5-shift average, and the adjacent 5-frame average are reused.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'scripts' / 'analysis' / 'student_pilot'), str(ROOT / 'scripts'), str(ROOT / 'src')]

import student_joint as joint  # noqa: E402
from eval_constrained_official import category_rows, d90_group_equal, object_delta  # noqa: E402
from eval_frozen_baseline import _collapse_sample  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import encode_numpy  # noqa: E402
from select_smoothie import core50_protocol  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.benchmarks import evaluate_core50  # noqa: E402
from smoothie.engine.feature_scale import moving_average  # noqa: E402
from smoothie.engine.masked_center import window_neighbors  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / 'outputs/smoothie_analysis/five_crop_control'
OFFICIAL = ROOT / 'outputs/smoothie_analysis/smooth_distill/official_dev/report.json'
MA5 = ROOT / 'outputs/smoothie_analysis/catalog_adapter/official_ma5.json'
RECORDS = ROOT / 'outputs/abo_prep/spin_records.jsonl'
OFFSETS = ((0, 0), (32, 0), (0, 32), (32, 32), (16, 16))


def write_protocol():
    protocol = {
        'locked_before_scores': True,
        'question': 'whether the 5-shift average is distinguishable from a general 5-feature average',
        'control': 'standard five-crop: bicubic resize of the existing 224 crop to 256, then four corners and the center',
        'offsets_left_top': [list(pair) for pair in OFFSETS],
        'crop_size': 224,
        'resized_canvas': 256,
        'resize': 'PIL bicubic, the resize already used by crop_square',
        'aggregation': 'L2-normalize each crop, mean, L2-normalize again, same order as the 5-shift average',
        'forwards_per_image': 5,
        'encoder': 'Frozen DINOv2 ViT-B/14 CLS, no training',
        'metrics': ['D5', 'D90 group-equal', 'rank', 'variance', 'CORe50 development mAP', 'R@1'],
        'intervals': 'existing group or object bootstrap, 10000 draws, seed 0, for the new control and the reconstructed 5-frame average',
        'reuse': ['official_dev Frozen and frozen_5view', 'official_ma5 adjacent 5-frame points', 'Frozen feature caches'],
        'excluded': ['ALOI', 'Toybox 73', 'official test', 'DAVIS', '336 patch pooling', 'training', 'distillation', 'a second crop geometry'],
        'failure_judgments': 'unchanged',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=1))
    return protocol


def five_crops(image):
    if image.shape != (224, 224, 3):
        raise RuntimeError(f'expected the existing 224 crop, found {image.shape}')
    canvas = np.asarray(Image.fromarray(np.ascontiguousarray(image), mode='RGB').resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8)
    crops = [np.ascontiguousarray(canvas[top:top + 224, left:left + 224]) for left, top in OFFSETS]
    if any(crop.shape != (224, 224, 3) for crop in crops):
        raise RuntimeError('a five-crop is not 224')
    return crops


def five_crop_average(encode, images):
    flat = [crop for image in images for crop in five_crops(image)]
    encoded = encode_numpy(encode, flat).reshape(len(images), 5, 768)
    mean = encoded.mean(axis=1)
    return mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)


def ma5_abo(features):
    closed = {}
    with RECORDS.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                closed[row['spin_id']] = bool(row.get('closed_index'))
    by_spin = defaultdict(dict)
    for key, vector in features.items():
        spin_id, azimuth = key.split(':')
        by_spin[spin_id][int(azimuth)] = l2_normalize_rows(vector.reshape(1, -1))[0].astype(np.float32)
    mapped = {}
    for spin_id, views in by_spin.items():
        available = {azimuth for azimuth in views if azimuth not in ROI_AZIMUTHS}
        for azimuth, center in views.items():
            if azimuth in ROI_AZIMUTHS:
                continue
            neighbors = window_neighbors(azimuth, closed.get(spin_id, False), available)
            if neighbors is None:
                mapped[f'{spin_id}:{azimuth}'] = center
            else:
                stacked = np.stack([views[item] for item in neighbors])
                mapped[f'{spin_id}:{azimuth}'] = moving_average(center, stacked)
    return mapped


def ma5_core(features, manifest):
    grouped = defaultdict(list)
    for row in manifest['frames']:
        grouped[(row['session'], row['object_id'])].append(row)
    output = {}
    for rows in grouped.values():
        ordered = sorted(rows, key=lambda item: int(item['frame'].rsplit('_', 1)[1]))
        vectors = {int(item['frame'].rsplit('_', 1)[1]): l2_normalize_rows(features[item['frame']].reshape(1, -1))[0] for item in ordered}
        for item in ordered:
            index = int(item['frame'].rsplit('_', 1)[1])
            needed = (index - 2, index - 1, index + 1, index + 2)
            if any(frame not in vectors for frame in needed):
                output[item['frame']] = vectors[index].astype(np.float32)
                continue
            neighbors = np.stack([vectors[frame] for frame in needed])
            output[item['frame']] = moving_average(vectors[index].astype(np.float32), neighbors.astype(np.float32))
    return output


def geometry(features, frozen_features, protocol, metas, published):
    groups = joint.per_group_d5(protocol, features)
    frozen_groups = joint.per_group_d5(protocol, frozen_features)
    ids = sorted(groups)
    delta = family_mean_delta(
        np.array([frozen_groups[i] for i in ids]),
        np.array([groups[i] for i in ids]),
        ids,
        np.random.default_rng(0),
    )
    collapse = _collapse_sample(features, metas)
    return {
        'd5': float(np.mean(list(groups.values()))),
        'd5_difference': delta,
        'd90': d90_group_equal(protocol, features)['mean'],
        'rank': collapse['normalized_effective_rank'],
        'variance': collapse['mean_variance'],
        'published_frozen_d5': published['d5'],
    }


def retrieval(features, frozen_features, protocol):
    rows = category_rows(protocol, features)
    frozen_rows = category_rows(protocol, frozen_features)
    scored = evaluate_core50(protocol, features)['same_category']
    return {
        'mAP': scored['mAP'],
        'recall_at_1': scored['recall_at_1'],
        'mAP_difference': object_delta(frozen_rows, rows, 'mAP'),
        'recall_difference': object_delta(frozen_rows, rows, 'recall_at_1'),
    }


def main():
    protocol = write_protocol()
    if not protocol['locked_before_scores']:
        raise SystemExit('the five-crop geometry is not locked')
    official = json.loads(OFFICIAL.read_text())
    saved_ma5 = json.loads(MA5.read_text())
    published = official['abo_validation']['frozen']
    abo_protocol = joint._protocol_from_cache()
    records = joint.val_records()
    with np.load(joint.BASE / 'features/dinov2_vitb14/fixed.npz') as stored:
        abo_keys = [str(key) for key in stored['keys']]
        frozen_abo = joint.feature_dict(abo_keys, np.array(stored['features'], copy=True))
    with np.load(joint.BASE / 'features/dinov2_vitb14/core50.npz') as stored:
        core_keys = [str(key) for key in stored['keys']]
        frozen_core = joint.feature_dict(core_keys, np.array(stored['features'], copy=True))
    manifest = json.loads((joint.BASE / 'core50_manifest.json').read_text())
    metas = [json.loads(path.read_text()) for path in sorted((joint.BASE / 'abo_cache').glob('*.json'))]
    core_protocol = core50_protocol()
    frozen_geometry = geometry(frozen_abo, frozen_abo, abo_protocol, metas, published)
    joint.require_close('D5', frozen_geometry['d5'], published['d5'])
    joint.require_close('D90', d90_group_equal(abo_protocol, frozen_abo)['mean'], published['d90']['mean'])
    joint.require_close('rank', _collapse_sample(frozen_abo, metas)['normalized_effective_rank'], published['rank'])
    joint.require_close('variance', _collapse_sample(frozen_abo, metas)['mean_variance'], published['variance'])
    frozen_retrieval = evaluate_core50(core_protocol, frozen_core)['same_category']
    joint.require_close('mAP', frozen_retrieval['mAP'], official['core50_development']['frozen']['mAP'])
    aligned = geometry(ma5_abo(frozen_abo), frozen_abo, abo_protocol, metas, published)
    aligned_retrieval = retrieval(ma5_core(frozen_core, manifest), frozen_core, core_protocol)
    joint.require_close('MA-5 D5', aligned['d5'], saved_ma5['abo_validation']['ma5']['d5'], tol=1e-6)
    joint.require_close('MA-5 rank', aligned['rank'], saved_ma5['abo_validation']['ma5']['normalized_effective_rank'], tol=1e-6)
    joint.require_close('MA-5 variance', aligned['variance'], saved_ma5['abo_validation']['ma5']['mean_variance'], tol=1e-8)
    joint.require_close('MA-5 mAP', aligned_retrieval['mAP'], saved_ma5['core50_development_same_category']['ma5']['mAP'], tol=1e-6)
    joint.require_close('MA-5 R@1', aligned_retrieval['recall_at_1'], saved_ma5['core50_development_same_category']['ma5']['recall_at_1'], tol=1e-6)
    print(json.dumps({'ma5_aligned': True, 'group_equal_d90': aligned['d90']}), flush=True)
    device = torch.device('cuda:0')
    model = BlockStudent().to(device).eval()

    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch.to(device), device))

    sample = []
    for key in abo_keys[:16]:
        spin, azimuth = key.split(':')
        sample.append(joint.val_crop(spin, int(azimuth), records[spin]['square']))
    checked = encode_numpy(encode, sample)
    cosines = [float(np.dot(joint.unit(checked[index:index + 1])[0], joint.unit(frozen_abo[abo_keys[index]][None])[0])) for index in range(16)]
    if min(cosines) < 0.999:
        raise SystemExit(f'validation crops do not match Frozen, min cosine {min(cosines)}')
    core_images = {}
    for path in sorted((joint.BASE / 'core50_cache').glob('*.npz')):
        with np.load(path) as data:
            for image, key in zip(data['images'], data['keys']):
                core_images[str(key)] = np.asarray(image, dtype=np.uint8)
    if set(core_images) != set(core_keys):
        raise SystemExit('CORe50 images and Frozen features do not have the same frames')

    def encode_bank(keys, image_of, matrix_path):
        matrix = np.lib.format.open_memmap(matrix_path, mode='w+', dtype=np.float32, shape=(len(keys), 768))
        started = time.perf_counter()
        speed = None
        for start in range(0, len(keys), 32):
            chunk = keys[start:start + 32]
            rows = five_crop_average(encode, [image_of(key) for key in chunk])
            matrix[start:start + len(chunk)] = rows
            done = start + len(chunk)
            if speed is None and done >= 256:
                elapsed = time.perf_counter() - started
                rate = done / elapsed
                speed = {
                    'measured_images': done,
                    'measured_seconds': elapsed,
                    'images_per_second': rate,
                    'forwards_per_image': 5,
                    'projected_seconds_for_remaining': (len(abo_keys) + len(core_keys) - done) / rate,
                }
                print(json.dumps({'speed': speed}), flush=True)
        matrix.flush()
        return time.perf_counter() - started, speed

    def abo_image(key):
        spin, azimuth = key.split(':')
        return joint.val_crop(spin, int(azimuth), records[spin]['square'])

    abo_seconds, speed = encode_bank(abo_keys, abo_image, OUT / 'abo_five_crop.npy')
    core_seconds, _speed = encode_bank(core_keys, core_images.__getitem__, OUT / 'core_five_crop.npy')
    crop_abo = joint.feature_dict(abo_keys, np.array(np.load(OUT / 'abo_five_crop.npy', mmap_mode='r'), copy=True))
    crop_core = joint.feature_dict(core_keys, np.array(np.load(OUT / 'core_five_crop.npy', mmap_mode='r'), copy=True))
    crop_geometry = geometry(crop_abo, frozen_abo, abo_protocol, metas, published)
    crop_retrieval = retrieval(crop_core, frozen_core, core_protocol)
    paired = official['core50_object_paired']['frozen_to_frozen_5view']
    report = {
        'training_minutes': 0,
        'failure_judgments': 'unchanged',
        'five_crop_locked_before_scores': True,
        'extraction': {'abo_images': len(abo_keys), 'core_images': len(core_keys), 'abo_seconds': abo_seconds, 'core_seconds': core_seconds, 'speed': speed, 'frozen_match_min_cosine': min(cosines)},
        'comparison': {
            'frozen': {'forwards': 1, 'd5': published['d5'], 'd90': published['d90']['mean'], 'rank': published['rank'], 'variance': published['variance'], 'map': official['core50_development']['frozen']['mAP'], 'recall_at_1': official['core50_development']['frozen']['recall_at_1']},
            'five_shift': {'forwards': 5, 'd5': official['abo_validation']['frozen_5view']['d5'], 'd90': official['abo_validation']['frozen_5view']['d90']['mean'], 'rank': official['abo_validation']['frozen_5view']['rank'], 'variance': official['abo_validation']['frozen_5view']['variance'], 'map': official['core50_development']['frozen_5view']['mAP'], 'recall_at_1': official['core50_development']['frozen_5view']['recall_at_1'], 'map_difference': paired['mAP'], 'recall_difference': paired['recall_at_1']},
            'adjacent_five_frame': {'forwards': 'five cached neighboring frames', 'd5': aligned['d5'], 'd5_difference': aligned['d5_difference'], 'd90': aligned['d90'], 'saved_curve90_small': saved_ma5['abo_validation']['ma5']['d90'], 'rank': aligned['rank'], 'variance': aligned['variance'], 'map': aligned_retrieval['mAP'], 'recall_at_1': aligned_retrieval['recall_at_1'], 'map_difference': aligned_retrieval['mAP_difference'], 'recall_difference': aligned_retrieval['recall_difference']},
            'five_crop': {'forwards': 5, 'd5': crop_geometry['d5'], 'd5_difference': crop_geometry['d5_difference'], 'd90': crop_geometry['d90'], 'rank': crop_geometry['rank'], 'variance': crop_geometry['variance'], 'map': crop_retrieval['mAP'], 'recall_at_1': crop_retrieval['recall_at_1'], 'map_difference': crop_retrieval['mAP_difference'], 'recall_difference': crop_retrieval['recall_difference']},
        },
    }
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.integer):
            return int(value)
        raise TypeError(f'cannot write {type(value)}')

    (OUT / 'report.json').write_text(json.dumps(report, indent=1, default=convert))
    print(json.dumps({'control_done': True, 'five_crop_d5': crop_geometry['d5'], 'five_crop_map': crop_retrieval['mAP'], 'five_crop_recall': crop_retrieval['recall_at_1']}), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
