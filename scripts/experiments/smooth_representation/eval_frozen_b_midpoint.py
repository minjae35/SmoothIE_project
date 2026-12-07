"""One locked development readout of the angular midpoint of Frozen and B."""
import numpy as np
import torch
import yaml

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import eval_smooth_representation_main as ev
from cache_anchor_motion import PROPOSED_SHA
from summarize_smooth_representation import holm, macro, spread, video


OUT = ev.AN / 'frozen_b_midpoint'
PROTOCOL = ev.ROOT / 'docs/plans/frozen_b_midpoint.md'
LOCK = 'd9692a0da25d5fb041849b3bd7a5e742f455369016b04a6a7044a7afe4860474'
BASES = ('frozen', 'proposed', 'patch_base')


def midpoint(x, y):
    mixed = ev.unit(0.5 * ev.unit(x) + 0.5 * ev.unit(y))
    np.testing.assert_allclose(np.linalg.norm(mixed, axis=-1), 1., atol=2e-6)
    return mixed


def clip_readout(frames, lock):
    frames = ev.unit(frames).reshape(-1, 8, 768)
    clips = ev.unit(np.concatenate([frames[:, :4].mean(1), frames[:, 4:].mean(1)], axis=1).astype(np.float64))
    fit = np.array([r['class'] for r in lock['fit']])
    truth = np.array([r['class'] for r in lock['eval']])
    assert len(clips) == len(fit) + len(truth)
    hits = (clips[len(fit):] @ clips[:len(fit)].T).argmax(1)
    return (fit[hits] == truth).astype(int)


def summarize(raw, flags, families, labels, clips):
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    ids = sorted(raw['frozen']['identity'])
    stats = {}
    for name, r in raw.items():
        assert sorted(r['identity']) == ids and set(r['geometry']['distances']) == set(families)
        values = dict(d5=[r['geometry']['distances'][f]['d5'] for f in families],
                      viewpoint=r['viewpoint'], **r['category'],
                      map=[r['identity'][i]['mAP'] for i in ids],
                      r1=[r['identity'][i]['recall_at_1'] for i in ids])
        stats[name] = {m: macro(np.asarray(x), groups if m in ('category', 'nearest') else [np.arange(len(x))])
                       for m, x in values.items()}
        stats[name]['video_1nn'] = video(flags[name], clips)

    def delta(base, metric, margin=0., sign=1):
        x, draws = stats['midpoint'][metric]
        y, ref = stats[base][metric]
        return spread(sign * (x - y), sign * (draws - ref), margin)

    effects = {b: {m: delta(b, m) for m in stats[b]} for b in BASES}
    ni = {}
    for m, bases, margin, sign in [
        ('category', ['frozen'], -.01, 1), ('nearest', ['frozen'], -.01, 1),
        ('viewpoint', ['frozen'], -2.5, -1), ('map', BASES[:2], -.002, 1),
        ('r1', BASES[:2], -.005, 1)
    ]:
        for b in bases:
            score = delta(b, m, margin, sign)
            status = 'unconfirmed'
            if score['lower'] > margin:
                status = 'pass'
            elif score['upper'] < margin:
                status = 'loss'
            ni[f'{m}_{b}'] = dict(**score, status=status)
    practical = {m: {b: delta(b, m, margin) for b in BASES[:2]}
                 for m, margin in [('map', .005), ('category', .01)]}
    adjusted = holm({m: max(v['p'] for v in both.values()) for m, both in practical.items()})
    geom = raw['midpoint']['geometry']
    gates = ev.geometry_gate(geom, raw['frozen']['geometry'])
    keys = ('windows_complete', 'd5_upper', 'p95_upper', 'd5_versus_frozen', 'excess',
            'fixed_e', 'jerk', 'turning', 'candidate_preservation')
    smooth = {k: gates['checks'][k] for k in keys}
    direction = {k: gates['versus_control'][k] for k in ('paired', 'jerk')}
    smooth.update({k + '_vs_frozen': v['passes_10'] for k, v in direction.items()})
    return dict(means={a: {k: p for k, (p, _) in d.items()} for a, d in stats.items()},
                effects=effects, noninferiority=ni, practical=practical, holm=adjusted,
                smoothness_checks=smooth, smoothness_pass=all(smooth.values()), direction_vs_frozen=direction,
                preservation_pass=geom['preservation']['passed'] and all(x['status'] == 'pass' for x in ni.values()),
                utility_pass=min(adjusted.values()) < .05 and all(x['status'] == 'pass' for k, x in ni.items()
                                                                  if not k.startswith('viewpoint')),
                structure={a: r['geometry']['preservation'] for a, r in raw.items()},
                archived_video_logistic={a: video(np.asarray(raw[a]['action']), clips)[0] for a in BASES})


@torch.inference_mode()
def main():
    assert ev.sha256(PROTOCOL) == LOCK
    if (OUT / 'results.json').exists():
        raise FileExistsError('The locked midpoint already has results')
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load((ev.DATA / 'config.lock.yaml').read_text())
    weights = ev.DEST / 'patch_base/model_028.pt'
    b_sha = ev.sha256(weights)
    assert b_sha == ev.read(ev.DEST / 'completion.json')['model_files']['patch_base/model_028.pt']
    assert b_sha == '9c641d7266767b3a49b7f769bdba374356483c40a57d897c69c80eaa704d341f'
    assert ev.sha256(ev.AN / 'smooth_distill/proposed.pt') == PROPOSED_SHA
    verified = ev.read(ev.DEV / 'verified.json')
    files = ('geometry', 'reference', 'core', 'video', 'video_proposed')
    for name in files:
        assert ev.sha256(ev.DEV / (name + '.npy')) == verified[name]['sha256']
    model = ev.Residual(cfg).cuda().eval()
    model.load_state_dict(torch.load(weights, weights_only=True))
    def endpoints(name):
        return ev.samples(name, None, None), ev.samples(name, model, 'cls_patch')

    assert (ev.DEST / 'dev_readout_lock.json').exists()
    rows, pairs, wins, _ = ev.prepare_readout()
    families = [r['family'] for r in rows]
    gallery = ev.read(ev.AN / 'instance_aware/multiview_lock.json')['eval']
    with np.load(ev.AN / 'abo2000_multiview_diagnosis/features.npz') as bank:
        ref_labels, labels = bank['fit_labels'], bank['dev_labels']
        assert list(bank['dev_ids']) == [r['family'] for r in gallery]
    with np.load(ev.AN / 'frozen_invertible_pilot/fit_features.npz') as ref:
        ends = ref['ends']
    raw = {a: ev.read(ev.DEST / 'evaluation' / (a + '.json')) for a in BASES}
    frozen, b = endpoints('geometry')
    geometry_shape = (len(rows), 72, 768)
    z = midpoint(frozen, b).reshape(geometry_shape).astype(np.float64)
    ix = {r['spin_id']: i for i, r in enumerate(rows)}
    def queries(features):
        grid = features.reshape(geometry_shape)
        return np.stack([grid[ix[r['spin_id']], r['views']] for r in gallery])
    for a, features in [('frozen', frozen), ('patch_base', b)]:
        with np.load(ev.DEST / 'evaluation' / (a + '_reference.npz')) as archived:
            np.testing.assert_allclose(queries(features), archived['q'], atol=3e-6)
    _, proposed, _ = ev.stack_cache(rows)
    geometry = ev.geometry(rows, pairs, wins, z, proposed, frozen.reshape(geometry_shape).astype(np.float64))
    reference = midpoint(*endpoints('reference'))
    assert len(reference) == ends[-1] and len(ends) == len(ref_labels)
    means = ev.unit(np.stack([reference[a:b].mean(0) for a, b in zip([0, *ends[:-1]], ends, strict=True)]))
    del reference
    core = [dict(frame=f"s{s['session']}/{s['object_id']}/{p.stem}", object_id=s['object_id'],
                 category=s['category'], session=s['session']) for s in ev.list_sequences() for p in s['paths']]
    core_z = midpoint(*endpoints('core'))
    identity = ev.retrieval_by_object(dict(zip([r['frame'] for r in core], core_z, strict=True)), core)
    raw['midpoint'] = dict(category=ev.family_flags(labels, ref_labels, means, queries(z)),
                           viewpoint=ev.pose(rows, z), geometry=geometry, identity=identity)
    clips = ev.read(ev.AN / 'instance_aware/hmdb51_lock.json')
    fit, query = ({(r['class'], r['source']) for r in clips[k]} for k in ('fit', 'eval'))
    assert fit.isdisjoint(query)
    vf, vb = endpoints('video')
    video_flags = {a: clip_readout(v, clips) for a, v in
                   [('frozen', vf), ('patch_base', vb), ('midpoint', midpoint(vf, vb)),
                    ('proposed', np.load(ev.DEV / 'video_proposed.npy', mmap_mode='r'))]}
    result = summarize(raw, video_flags, families, labels, clips['eval'])
    result['units'] = dict(geometry=len(rows), windows=len(wins), recognition=len(labels),
                           references=len(ref_labels), retrieval=len(identity), video_gallery=len(clips['fit']),
                           video_queries=len(clips['eval']), video_query_class_sources=len(query))
    result['receipt'] = dict(protocol_sha256=LOCK, b_sha256=b_sha, proposed_sha256=PROPOSED_SHA,
                             caches={k: verified[k]['sha256'] for k in files},
                             baseline_records={a: ev.sha256(ev.DEST / 'evaluation' / (a + '.json')) for a in BASES})
    OUT.mkdir(exist_ok=True)
    ev.dump(OUT / 'per_unit.json', dict(midpoint=raw['midpoint'], video_1nn=video_flags, families=families,
                                        recognition_families=[r['family'] for r in gallery]))
    ev.dump(OUT / 'results.json', result)


if __name__ == '__main__':
    main()
