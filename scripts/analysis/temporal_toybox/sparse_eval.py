"""Same-object held-out views, and new objects, for the three sparse-view arms."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0')]
from eval_smooth_representation_main import family_flags
from surface import Model, pooled
import dev_eval

OUT = ROOT / 'outputs/smoothie_analysis/sparse_views'
NAMES = ('frozen', 'control', 'local', 'far')
GRID = list(range(0, 72, 6))


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        for name in NAMES:
            if name != 'frozen':
                state = torch.load(OUT / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
                self.model.net.load_lora_state(state['model'])
            self.tails[name] = __import__('copy').deepcopy(self.model.bb.blocks[8:])

    def features(self, rgb, valid):
        bb = self.model.bb
        with torch.autocast('cuda', dtype=torch.bfloat16):
            image = __import__('smoothie.models.smoothie', fromlist=['normalize_uint8']).normalize_uint8(
                rgb.permute(0, 3, 1, 2), 'cuda')
            x = bb.prepare_tokens_with_masks(image)
            for block in bb.blocks[:8]:
                x = block(x)
        out = {}
        for name, layers in self.tails.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                y = x
                for block in layers:
                    y = block(y)
                patches = bb.norm(y)[:, 1:].float()
            out[name] = pooled(F.normalize(patches, dim=-1), valid).cpu().numpy()
        return out


def unit_rows(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def encode_paths(heads, paths):
    banks = {name: [] for name in NAMES}
    for start in range(0, len(paths), 32):
        images = []
        for path in paths[start:start + 32]:
            with Image.open(path) as im:
                images.append(np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        rgb = torch.from_numpy(np.stack(images)).cuda()
        valid = torch.ones(len(images), 24, 24, device='cuda')
        got = heads.features(rgb, valid)
        for name in NAMES:
            banks[name].append(got[name])
    return {name: np.concatenate(parts) for name, parts in banks.items()}


def same_object(heads, manifest):
    sys.path[:0] = [str(ROOT / 'scripts')]
    from pilot_whole_partial import frame_path
    spins = manifest['same_object']
    paths, index = [], {}
    present = np.zeros((len(spins), 72), dtype=bool)
    for row, spin in enumerate(spins):
        for azimuth in range(72):
            path = frame_path(spin, azimuth)
            if path.exists():
                index[(row, azimuth)] = len(paths)
                paths.append(path)
                present[row, azimuth] = True
    encoded = encode_paths(heads, paths)
    banks = {}
    for name in NAMES:
        volume = np.zeros((len(spins), 72, 768), dtype=np.float32)
        for (row, azimuth), slot in index.items():
            volume[row, azimuth] = encoded[name][slot]
        banks[name] = unit_rows(volume)
    return banks, present


def metrics(banks, present):
    n = present.shape[0]
    report = {}
    for name in NAMES:
        z = banks[name]
        distance, retrieval, pose = [], [], []
        for obj in range(n):
            gaps = [1 - float(np.dot(z[obj, g], z[obj, (g + 1) % 72]))
                    for g in GRID if present[obj, g] and present[obj, (g + 1) % 72]]
            distance.append(float(np.mean(gaps)) if gaps else np.nan)
            gallery = [a for a in GRID if present[obj, a]]
            queries = [a for a in range(0, 72, 2)
                       if a % 6 and present[obj, a] and a - a % 6 in gallery and (a - a % 6 + 6) % 72 in gallery]
            if queries and gallery:
                chosen = np.array(gallery)[(z[obj, queries] @ z[obj, gallery].T).argmax(1)]
                delta = np.abs(chosen - np.array(queries))
                pose.append(float(5 * np.minimum(delta, 72 - delta).mean()))
            else:
                pose.append(np.nan)
        ranks = [[] for _ in range(n)]
        for origin in GRID:
            query = (origin + 3) % 72
            gallery = (origin + 18) % 72
            keep = [obj for obj in range(n) if present[obj, query] and present[obj, gallery]]
            if len(keep) < 8:
                continue
            sims = z[keep, query] @ z[keep, gallery].T
            order = np.argsort(-sims, axis=1)
            rank = np.argmax(order == np.arange(len(keep))[:, None], axis=1) + 1
            for local, obj in enumerate(keep):
                ranks[obj].append(1.0 / rank[local])
        retrieval = [float(np.mean(v)) if v else np.nan for v in ranks]
        report[name] = dict(distance=np.array(distance), retrieval=np.array(retrieval), pose=np.array(pose))
    return report


def bootstrap(diff):
    draw = diff[np.random.default_rng(0).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    return dict(delta=float(diff.mean()), ci95=[float(v) for v in np.quantile(draw, [0.025, 0.975])])


def contrasts(report, key, lower_is_better):
    out = {}
    for other in ('control', 'far', 'frozen'):
        keep = np.isfinite(report['local'][key]) & np.isfinite(report[other][key])
        diff = report['local'][key][keep] - report[other][key][keep]
        packed = bootstrap(diff)
        packed['n'] = int(keep.sum())
        packed['local'] = float(report['local'][key][keep].mean())
        packed['other'] = float(report[other][key][keep].mean())
        if key == 'distance' and other == 'frozen':
            packed['relative_drop'] = float((packed['other'] - packed['local']) / packed['other'])
        out[other] = packed
    return out


def category_and_new(heads, manifest):
    dev_eval.OUT = ROOT / 'outputs/smoothie_analysis/selective_seed0'
    lock = json.loads((dev_eval.OUT / 'dev_lock.json').read_text())
    rgb = np.load(dev_eval.DATA / 'real_rgb.npy', mmap_mode='r')
    mask = np.load(dev_eval.DATA / 'real_valid.npy', mmap_mode='r')
    count = len(lock['abo'])
    banks = {name: np.lib.format.open_memmap(OUT / f'{name}_abo.npy', mode='w+', dtype='f', shape=(count, 768))
             for name in NAMES}
    for start in range(0, count, 32):
        sl = slice(start, min(start + 32, count))
        valid = torch.from_numpy(mask[sl].copy()).cuda()
        got = heads.features(torch.from_numpy(rgb[sl].copy()).cuda(), valid)
        for name in NAMES:
            banks[name][sl] = got[name]
    for value in banks.values():
        value.flush()
    labels = np.array([row['product_type'] for row in lock['cat']])
    fit_labels = np.array(lock['fit_labels'])
    categories = {}
    pose_banks, present = {}, np.ones((len(lock['pose_rows']), 72), dtype=bool)
    indices = np.array(lock['pose_indices'])
    for name, values in banks.items():
        means = unit_rows(np.stack([values[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
        flags = family_flags(labels, fit_labels, means, values[lock['cat_indices']].astype('d'))
        categories[name] = float(np.mean([flags['category'][labels == c].mean() for c in np.unique(labels)]))
        pose_banks[name] = unit_rows(np.asarray(values[indices], dtype=np.float64))
    return categories, metrics(pose_banks, present)


def gate(same):
    retrieval = same['retrieval']
    distance = same['distance']
    pose = same['pose']
    ok = True
    for other, row in retrieval.items():
        ok = ok and row['delta'] >= 0.005 and row['ci95'][0] > 0
    for other, row in distance.items():
        ok = ok and row['ci95'][1] < 0
    ok = ok and distance['frozen']['relative_drop'] >= 0.05
    for other, row in pose.items():
        if other == 'frozen':
            ok = ok and row['local'] <= row['other'] + 0.5
        else:
            ok = ok and row['local'] <= row['other']
    return bool(ok)


def main():
    begun = time.time()
    manifest = json.loads((OUT / 'manifest.json').read_text())
    heads = Heads()
    heads.model.bb.eval()
    for tail in heads.tails.values():
        tail.eval()
    with torch.inference_mode():
        banks, present = same_object(heads, manifest)
        same_raw = metrics(banks, present)
        categories, new_raw = category_and_new(heads, manifest)
    same = dict(retrieval=contrasts(same_raw, 'retrieval', False),
                distance=contrasts(same_raw, 'distance', True),
                pose=contrasts(same_raw, 'pose', True))
    new = dict(retrieval=contrasts(new_raw, 'retrieval', False),
               distance=contrasts(new_raw, 'distance', True),
               pose=contrasts(new_raw, 'pose', True),
               category=categories)
    frozen_category = categories['frozen']
    category_ok = all(frozen_category - categories[name] <= 0.01 for name in ('control', 'local', 'far'))
    passed = bool(gate(same) and category_ok)
    report = dict(same_object=same, new_object=new, category_within_1pp=category_ok,
                  passed=passed, eval_s=round(time.time() - begun, 2))
    (OUT / 'evaluation.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
