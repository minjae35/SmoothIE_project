"""Score locked held-out Toybox objects. Does not rewrite the protocol or the old 108."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/workspace/SmoothIE_project')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts/analysis/selective_seed0')]
from smoothie.metrics.retrieval import retrieval_scores_tie_aware
from surface import Model, pooled

OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox_heldout'
PRIOR = ROOT / 'outputs/smoothie_analysis/temporal_toybox'
PNG = Path('/dev/shm/toybox_heldout/png')
PATHS = {
    'c0': PRIOR / 'control/checkpoint.pt',
    's0': PRIOR / 'smooth/checkpoint.pt',
    'c1': PRIOR / 'replicates/seed1/control/checkpoint.pt',
    's1': PRIOR / 'replicates/seed1/smooth/checkpoint.pt',
    'c2': PRIOR / 'replicates/seed2/control/checkpoint.pt',
    's2': PRIOR / 'replicates/seed2/smooth/checkpoint.pt',
    'nonlocal': PRIOR / 'nonlocal/checkpoint.pt',
}
NAMES = ('frozen', 'c0', 's0', 'c1', 's1', 'c2', 's2', 'nonlocal')
CONTROL = ('c0', 'c1', 'c2')
SMOOTH = ('s0', 's1', 's2')


def locked_protocol():
    blob = (OUT / 'protocol.json').read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    expected = (OUT / 'protocol.sha256').read_text().strip()
    if digest != expected:
        raise SystemExit('protocol changed after it was locked')
    protocol = json.loads(blob)
    if not protocol.get('locked_before_scores'):
        raise SystemExit('protocol is not the pre-score lock')
    return protocol


class Heads:
    def __init__(self):
        self.model = Model()
        self.tails = {}
        self.notes = {}
        for name in NAMES:
            if name != 'frozen':
                state = torch.load(PATHS[name], map_location='cpu', weights_only=False)
                if state['step'] != 4000:
                    raise SystemExit(f'{name} has {state["step"]} steps')
                self.model.net.load_lora_state(state['model'])
                self.notes[name] = dict(arm=state['arm'], seed=state['seed'], lambda_smooth=state['lambda_smooth'],
                                        pair=state.get('pair'))
            self.tails[name] = __import__('copy').deepcopy(self.model.bb.blocks[8:])

    def features(self, rgb):
        bb = self.model.bb
        norm = __import__('smoothie.models.smoothie', fromlist=['normalize_uint8']).normalize_uint8
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens = bb.prepare_tokens_with_masks(norm(rgb.permute(0, 3, 1, 2), 'cuda'))
            for block in bb.blocks[:8]:
                tokens = block(tokens)
        for name, layers in self.tails.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hidden = tokens
                for block in layers:
                    hidden = block(hidden)
                patches = bb.norm(hidden)[:, 1:].float()
            yield name, F.normalize(patches, dim=-1)


def encode(heads, names):
    banks = {name: [] for name in NAMES}
    for start in range(0, len(names), 32):
        images = []
        for name in names[start:start + 32]:
            with Image.open(PNG / Path(name).name) as im:
                images.append(np.asarray(im.convert('RGB').resize((336, 336), Image.Resampling.BILINEAR)))
        rgb = torch.from_numpy(np.stack(images)).cuda()
        got = dict(heads.features(rgb))
        mask = torch.ones(rgb.shape[0], 24, 24, device='cuda')
        for name in NAMES:
            banks[name].append(pooled(got[name], mask).cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in banks.items()}


def bootstrap(diff):
    draw = diff[np.random.default_rng(0).integers(0, len(diff), size=(10000, len(diff)))].mean(1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return dict(delta=float(diff.mean()), ci95=[float(low), float(high)])


def main():
    protocol = locked_protocol()
    rows = protocol['objects']
    if len(rows) != 73:
        raise SystemExit(f'expected the locked 73 objects, found {len(rows)}')
    names = []
    for row in rows:
        names.extend(row['rxplus'])
        names.extend(row['ryplus'])
        names.extend(row['series'])
    unique = list(dict.fromkeys(names))
    missing = [name for name in unique if not (PNG / Path(name).name).is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} frames are not on disk')
    heads = Heads()
    with torch.inference_mode():
        encoded = encode(heads, unique)
    banks = {name: dict(zip(unique, encoded[name], strict=True)) for name in NAMES}
    by_cat = {}
    for row in rows:
        by_cat.setdefault(row['category'], []).append(row)
    per = {name: [] for name in NAMES}
    for row in rows:
        peers = by_cat[row['category']]
        gallery_keys = [key for item in peers for key in item['rxplus']]
        ids = [item['id'] for item in peers for _ in item['rxplus']]
        for name in NAMES:
            query = np.stack([banks[name][key] for key in row['ryplus']])
            gallery = np.stack([banks[name][key] for key in gallery_keys])
            seq = np.stack([banks[name][key] for key in row['series']])
            retrieved = retrieval_scores_tie_aware(query, [row['id']] * len(query), gallery, ids)
            per[name].append(dict(
                id=row['category'] + '/' + row['id'],
                category=row['category'],
                map=float(retrieved['mAP']),
                distance=float((1 - (seq[1:] * seq[:-1]).sum(1)).mean()),
            ))
    order = [row['category'] + '/' + row['id'] for row in rows]
    for name in NAMES:
        got = [row['id'] for row in per[name]]
        if got != order:
            raise SystemExit(f'object order drifted for {name}')

    def column(names, key):
        stack = np.stack([np.array([row[key] for row in per[name]]) for name in names])
        return stack.mean(0)

    summary = dict(objects=73, not_for_selection=True)
    for key in ('distance', 'map'):
        frozen = np.array([row[key] for row in per['frozen']])
        control = column(CONTROL, key)
        smooth = column(SMOOTH, key)
        block = dict(
            frozen=float(frozen.mean()),
            control=float(control.mean()),
            smooth=float(smooth.mean()),
            smooth_minus_control=bootstrap(smooth - control),
            smooth_minus_frozen=bootstrap(smooth - frozen),
            seeds={name: float(np.mean([row[key] for row in per[name]])) for name in CONTROL + SMOOTH},
        )
        if key == 'distance':
            block['relative_drop_vs_control'] = float((control.mean() - smooth.mean()) / control.mean())
        summary[key] = block

    distance_ci = summary['distance']['smooth_minus_control']['ci95']
    map_ci = summary['map']['smooth_minus_control']['ci95']
    identity = summary['map']['smooth_minus_frozen']
    gates = dict(
        distance_relative=summary['distance']['relative_drop_vs_control'] >= 0.05,
        distance_interval=distance_ci[1] < 0,
        map_margin=summary['map']['smooth_minus_control']['delta'] >= 0.005,
        map_interval=map_ci[0] > 0,
        identity_floor=identity['delta'] >= -0.005,
    )
    summary['gates'] = gates
    summary['passed'] = all(gates.values())
    summary['identity_interval'] = identity

    categories = {}
    for cat in protocol['population']['heldout_counts']:
        index = [i for i, row in enumerate(rows) if row['category'] == cat]
        cell = dict(objects=len(index))
        for key in ('distance', 'map'):
            frozen = np.array([per['frozen'][i][key] for i in index])
            control = column(CONTROL, key)[index]
            smooth = column(SMOOTH, key)[index]
            cell[key] = dict(
                frozen=float(frozen.mean()), control=float(control.mean()), smooth=float(smooth.mean()),
                smooth_minus_control=bootstrap(smooth - control),
                smooth_minus_frozen=bootstrap(smooth - frozen),
            )
        categories[cat] = cell
    summary['categories'] = categories

    nonlocal_block = {}
    for key in ('distance', 'map'):
        other = np.array([row[key] for row in per['nonlocal']])
        control0 = np.array([row[key] for row in per['c0']])
        frozen = np.array([row[key] for row in per['frozen']])
        nonlocal_block[key] = dict(
            score=float(other.mean()),
            versus_control_seed0=bootstrap(other - control0),
            versus_frozen=bootstrap(other - frozen),
        )
    summary['nonlocal_auxiliary'] = dict(
        limitation='seed 0 only; L2 gradient median was 1.73 times the adjacent term; lambda was not rescaled; the pair is the InfoNCE positive',
        not_a_gate=True,
        scores=nonlocal_block,
        checkpoint=heads.notes['nonlocal'],
    )
    summary['objects_scored'] = {name: per[name] for name in ('frozen', 'c0', 's0', 'c1', 's1', 'c2', 's2', 'nonlocal')}
    (OUT / 'results.json').write_text(json.dumps(summary, indent=1))
    public = {key: summary[key] for key in ('objects', 'passed', 'gates', 'distance', 'map', 'identity_interval', 'categories', 'nonlocal_auxiliary')}
    print(json.dumps(public, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
