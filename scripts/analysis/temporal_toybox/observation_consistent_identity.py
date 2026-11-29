"""Identity margin of the locked 59-object quads. No training and no new renders.

The gallery is every kept object's stored 0-degree view. Queries are the other
views, so the query image is not in the gallery. Replacing both lighting
displacements by their mean is an oracle edit that sees both lights. It is not
a trained model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox/observation_consistent'
sys.path[:0] = [str(ROOT / 'scripts/analysis/temporal_toybox')]
from observation_consistent_score import Heads, bootstrap, components, locked

NAMES = ('frozen', 'control', 'smooth')


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def readout(query, gallery):
    sims = query @ gallery.T
    positive = np.einsum('nd,nd->n', query, gallery)
    off = sims.copy()
    np.fill_diagonal(off, -2)
    margin = positive - off.max(1)
    rank = 1 + (off >= positive[:, None] - 1e-5).sum(1)
    error = (rank > 1).astype(np.float64)
    return margin, rank.astype(np.float64), error


def pack(margin, rank, error):
    return dict(margin=bootstrap(margin), rank=bootstrap(rank), error=bootstrap(error),
                errors=int(error.sum()))


def main():
    locked()
    meta = json.loads((OUT / 'objects.json').read_text())
    images = np.load(OUT / 'quads.npy')
    keep = np.array([i for i, uid in enumerate(meta['order']) if uid not in set(meta['excluded_before_scores'])])
    if len(keep) != 59:
        raise SystemExit(f'expected the existing 59 objects, found {len(keep)}')
    heads = Heads()
    flat = images.reshape(64 * 4, 336, 336, 3)
    encoded = {name: [] for name in NAMES}
    with torch.inference_mode():
        for start in range(0, len(flat), 32):
            got = heads.features(torch.from_numpy(np.ascontiguousarray(flat[start:start + 32])).cuda())
            for name in NAMES:
                encoded[name].append(got[name].detach().cpu().numpy())
    summary = {}
    ratio_check = {}
    for name in NAMES:
        z = unit(np.concatenate(encoded[name]).reshape(64, 2, 2, 768)[keep])
        common, variance, total = components(z)
        if name == 'frozen' and abs(float(total.mean()) - 0.033561281859874725) > 1e-6:
            raise SystemExit('frozen distance does not match the stored decomposition')
        share = variance / np.maximum(total, 1e-12)
        ratio = float(variance.mean() / total.mean())
        cov = float(np.mean((share - share.mean()) * (total - total.mean())))
        ratio_check[name] = dict(
            mean_of_ratios=float(share.mean()),
            ratio_of_means=ratio,
            gap=float(share.mean() - ratio),
            gap_from_covariance=float(-cov / total.mean()),
            covariance_share_total=cov,
        )
        anchor_a = z[:, 0, 0]
        anchor_b = z[:, 1, 0]
        delta_mean = 0.5 * ((z[:, 0, 1] - anchor_a) + (z[:, 1, 1] - anchor_b))
        edited_a = unit(anchor_a + delta_mean)
        edited_b = unit(anchor_b + delta_mean)
        gallery = anchor_a
        roles = {
            'same_viewpoint_other_light': anchor_b,
            'rotation_same_light': z[:, 0, 1],
            'rotation_other_light': z[:, 1, 1],
            'edited_rotation_same_light': edited_a,
            'edited_rotation_other_light': edited_b,
        }
        measured = {role: pack(*readout(query, gallery)) for role, query in roles.items()}
        contrasts = {}
        for role, edited in (('rotation_same_light', 'edited_rotation_same_light'),
                             ('rotation_other_light', 'edited_rotation_other_light')):
            base = readout(roles[role], gallery)
            alt = readout(roles[edited], gallery)
            contrasts[role] = dict(
                margin=bootstrap(alt[0] - base[0]),
                rank=bootstrap(base[1] - alt[1]),
                error=bootstrap(base[2] - alt[2]),
                errors_before=int(base[2].sum()),
                errors_after=int(alt[2].sum()),
            )
        light = np.sqrt(np.sum((anchor_a - anchor_b) ** 2, axis=-1))
        response = np.sqrt(np.sum(((z[:, 0, 1] - anchor_a) - (z[:, 1, 1] - anchor_b)) ** 2, axis=-1))
        summary[name] = dict(
            objects=59,
            gallery='stored 0-degree view of each kept object; query images excluded',
            measured=measured,
            oracle_edit_minus_original=contrasts,
            separation=dict(
                same_viewpoint_light_l2=bootstrap(light),
                viewpoint_response_disagreement_l2=bootstrap(response),
            ),
        )
    payload = dict(
        development_only=True,
        independent_evaluation=False,
        oracle_edit='Both lights determine the shared displacement. This is not a trained model.',
        training=False,
        ratio_identity=ratio_check,
        models=summary,
    )
    (OUT / 'identity_effect.json').write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
