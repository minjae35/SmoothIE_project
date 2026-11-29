"""Decompose common viewpoint change and light-condition variance. No training."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/observation_consistent'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis/selective_seed0'),
                str(ROOT / 'scripts/analysis/temporal_toybox')]
from surface import Model, pooled

NAMES = ('frozen', 'control', 'smooth')


def locked():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != (OUT / 'protocol.sha256').read_text().strip():
        raise SystemExit('protocol changed after the lock')
    return json.loads(blob)


def algebra():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(32, 4, 16))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    delta_a = z[:, 1] - z[:, 0]
    delta_b = z[:, 3] - z[:, 2]
    mean = 0.5 * (delta_a + delta_b)
    common = 0.5 * np.sum(mean * mean, axis=-1)
    variance = 0.125 * np.sum((delta_a - delta_b) ** 2, axis=-1)
    cosine = 0.5 * ((1 - np.sum(z[:, 0] * z[:, 1], axis=-1)) + (1 - np.sum(z[:, 2] * z[:, 3], axis=-1)))
    if np.max(np.abs(common + variance - cosine)) > 1e-8:
        raise SystemExit('the distance decomposition is not exact')


def bootstrap(values):
    draw = values[np.random.default_rng(0).integers(0, len(values), size=(10000, len(values)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(mean=float(values.mean()), ci95=[float(low), float(high)])


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        prior = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
        for name in NAMES:
            if name != 'frozen':
                state = torch.load(prior / name / 'checkpoint.pt', map_location='cpu', weights_only=False)
                if state['step'] != 4000 or state['seed'] != 0:
                    raise SystemExit(f'{name} is not the locked temporal checkpoint')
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
            out[name] = pooled(patches, torch.ones(patches.shape[0], 24, 24, device='cuda'))
        return out


def components(z):
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    # z: objects, light, azimuth
    delta_a = z[:, 0, 1] - z[:, 0, 0]
    delta_b = z[:, 1, 1] - z[:, 1, 0]
    mean = 0.5 * (delta_a + delta_b)
    common = 0.5 * np.sum(mean * mean, axis=-1)
    variance = 0.125 * np.sum((delta_a - delta_b) ** 2, axis=-1)
    total = common + variance
    if np.max(np.abs(total - 0.5 * (
            (1 - np.sum(z[:, 0, 0] * z[:, 0, 1], -1)) + (1 - np.sum(z[:, 1, 0] * z[:, 1, 1], -1))))) > 1e-6:
        raise SystemExit('measured features do not satisfy the decomposition')
    return common, variance, total


def main():
    protocol = locked()
    algebra()
    meta = json.loads((OUT / 'objects.json').read_text())
    if 'excluded_before_scores' not in meta:
        raise SystemExit('pixel exclusion was not fixed before scoring')
    images = np.load(OUT / 'quads.npy')
    if images.shape[0] != 64:
        raise SystemExit('quad cache is not the locked 64 objects')
    keep = [index for index, uid in enumerate(meta['order']) if uid not in set(meta['excluded_before_scores'])]
    if len(keep) != meta['kept']:
        raise SystemExit('kept count does not match the exclusion list')
    heads = Heads()
    flat = images.reshape(64 * 4, 336, 336, 3)
    encoded = {name: [] for name in NAMES}
    with torch.inference_mode():
        for start in range(0, len(flat), 32):
            got = heads.features(torch.from_numpy(np.ascontiguousarray(flat[start:start + 32])).cuda())
            for name in NAMES:
                encoded[name].append(got[name].cpu().numpy())
    banks = {name: np.concatenate(parts).reshape(64, 2, 2, 768) for name, parts in encoded.items()}
    parts = {name: components(banks[name][keep]) for name in NAMES}
    frozen_total = parts['frozen'][2]
    summary = {}
    for name in NAMES:
        common, variance, total = parts[name]
        share_c = common / np.maximum(total, 1e-12)
        share_v = variance / np.maximum(total, 1e-12)
        summary[name] = dict(
            objects=len(keep),
            total=bootstrap(total),
            common=bootstrap(common),
            variance=bootstrap(variance),
            common_share=bootstrap(share_c),
            variance_share=bootstrap(share_v),
            counterfactual_minus_frozen_total=bootstrap(common - frozen_total),
        )
    summary['development_only'] = True
    summary['independent_evaluation'] = False
    summary['excluded_identical_objects'] = meta['excluded_before_scores']
    summary['training'] = False
    (OUT / 'results.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
