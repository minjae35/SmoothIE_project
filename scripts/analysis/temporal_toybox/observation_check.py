"""Do observation changes destabilize the existing temporal representations?

Uses saved Objaverse renders and the seed-0 checkpoints. No training.
"""
import importlib.util
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis/selective_seed0')]
from surface import Model, pooled

RENDERS = Path('/dev/shm/smoothie_surface_v1/crop/renders/train')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
NAMES = ('frozen', 'control', 'smooth')


def read_png(archive, name):
    with Image.open(io.BytesIO(archive.read('rgb/' + name + '.png'))) as im:
        return np.asarray(im.convert('RGB'), dtype=np.uint8)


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


def load_holdout():
    zips = sorted(RENDERS.glob('*.zip'))[-64:]
    images = []
    index = {}
    light_pairs = []
    five_pairs = []
    panels = []
    for obj, path in enumerate(zips):
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read('meta.json'))
            wanted = {}
            grouped = defaultdict(list)
            for name, view in meta['views'].items():
                key = (view['el'], round(view['az']) % 360, view['light'], view['bg'])
                grouped[(view['el'], view['bg'], view['light'])].append(round(view['az']) % 360)
                wanted[key] = name
            # same view, two lights, same background
            by_view = defaultdict(dict)
            for (el, az, light, bg), name in wanted.items():
                by_view[(el, az, bg)][light] = name
            for key, lights in by_view.items():
                if set(lights) == {0, 1}:
                    light_pairs.append((obj, lights[0], lights[1]))
            for name, view in meta['views'].items():
                if not name.endswith('_d00'):
                    continue
                other = name.replace('_d00', '_d05')
                pair = meta['views'][other]
                gap = min((view['az'] - pair['az']) % 360, (pair['az'] - view['az']) % 360)
                if view['light'] == pair['light'] and view['bg'] == pair['bg'] and abs(gap - 5) < 1e-3:
                    five_pairs.append((obj, name, other))
            for el in (15, 35):
                for bg in (0, 1):
                    both = set(grouped[(el, bg, 0)]) & set(grouped[(el, bg, 1)])
                    if len(both) >= 2:
                        panels.append((obj, el, bg, tuple(sorted(both))))
            for key, name in wanted.items():
                images.append(read_png(archive, name))
                index[key[:0] or (obj, *key)] = len(images) - 1
    return np.stack(images), index, light_pairs, five_pairs, panels


def main():
    images, index, light_pairs, five_pairs, panels = load_holdout()
    heads = Heads()
    feats = {name: [] for name in NAMES}
    with torch.inference_mode():
        for start in range(0, len(images), 32):
            got = dict(heads.features(torch.from_numpy(np.ascontiguousarray(images[start:start + 32])).cuda()))
            for name in NAMES:
                feats[name].append(pooled(got[name], torch.ones(got[name].shape[0], 24, 24, device='cuda')).cpu().numpy())
    bank = {name: np.concatenate(parts) for name, parts in feats.items()}

    def vec(name, obj, el, az, light, bg):
        return bank[name][index[(obj, el, az, light, bg)]]

    report = {}
    for name in NAMES:
        light_d = []
        changed = 0
        for obj, left, right in light_pairs:
            # names are view names; recover from stored index via pair lists of names is awkward.
            light_d.append(None)
        report[name] = {}
    # Rebuild pair coordinates from the index keys rather than view names.
    # light_pairs currently store view names. Recompute coordinates.
    coords = defaultdict(dict)
    for (obj, el, az, light, bg), slot in index.items():
        coords[(obj, el, az, bg)][light] = slot
    five = []
    # five_pairs store names; recompute from azimuths.
    by_bucket = defaultdict(list)
    for (obj, el, az, light, bg), slot in index.items():
        by_bucket[(obj, el, light, bg)].append(az)
    five_slots = []
    for key, azimuths in by_bucket.items():
        present = set(azimuths)
        for az in present:
            if (az + 5) % 360 in present:
                obj, el, light, bg = key
                five_slots.append((coords[(obj, el, az, bg)][light], coords[(obj, el, (az + 5) % 360, bg)][light]))
    light_slots = []
    for key, lights in coords.items():
        if set(lights) >= {0, 1}:
            a = images[lights[0]]
            b = images[lights[1]]
            if np.any(a != b):
                light_slots.append((lights[0], lights[1]))
    wide = []
    for (obj, el, az, light, bg), slot in list(index.items()):
        pass
    for (obj, el, bg_key) in {(obj, el, bg) for (obj, el, az, bg) in coords}:
        shared = [az for az in range(360) if 0 in coords.get((obj, el, az, bg_key), {}) and 1 in coords.get((obj, el, az, bg_key), {})]
        for i, left in enumerate(shared):
            for right in shared[i + 1:]:
                wide.append((obj, el, bg_key, left, right))

    def dist(name, slots):
        a = np.stack([bank[name][i] for i, _ in slots])
        b = np.stack([bank[name][j] for _, j in slots])
        return 1 - np.sum(a * b, axis=1)

    def consistency(name):
        cosines = []
        norms = []
        for obj, el, bg, left, right in wide:
            u = bank[name][coords[(obj, el, right, bg)][0]] - bank[name][coords[(obj, el, left, bg)][0]]
            v = bank[name][coords[(obj, el, right, bg)][1]] - bank[name][coords[(obj, el, left, bg)][1]]
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 1e-6 or nv < 1e-6:
                continue
            cosines.append(float(np.dot(u, v) / (nu * nv)))
            norms.append((float(nu), float(nv)))
        return cosines, norms

    def retrieval(name, cross_light):
        # Identity AP when the gallery viewpoint differs by the available shared gap.
        scores = []
        for obj, el, bg, left, right in wide:
            query_light, gallery_light = 0, (1 if cross_light else 0)
            queries = np.stack([bank[name][coords[(o, el, left, bg)][query_light]]
                                 for o, e, b, a, c in wide if (e, b, a, c) == (el, bg, left, right)])
            gallery = np.stack([bank[name][coords[(o, el, right, bg)][gallery_light]]
                                 for o, e, b, a, c in wide if (e, b, a, c) == (el, bg, left, right)])
            if len(queries) < 8:
                continue
            sims = queries @ gallery.T
            positive = np.diag(sims)
            off = sims.copy()
            np.fill_diagonal(off, -2)
            ahead = (off >= positive[:, None] - 1e-5).sum(1)
            scores.append(float(np.mean(1 / (ahead + 1))))
        return float(np.mean(scores)) if scores else None

    out = dict(objects=64, light_pairs=len(light_slots), five_pairs=len(five_slots), viewpoint_pairs=len(wide))
    for name in NAMES:
        light = dist(name, light_slots)
        five = dist(name, five_slots)
        cosines, norms = consistency(name)
        out[name] = dict(
            light_distance=float(light.mean()),
            five_distance=float(five.mean()),
            light_over_five=float(light.mean() / five.mean()),
            delta_cosine=float(np.mean(cosines)),
            delta_norm=float(np.mean(norms)),
            retrieval_same_light=retrieval(name, False),
            retrieval_cross_light=retrieval(name, True))
    (OUT / 'observation_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
