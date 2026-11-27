"""Verify the six finished trajectories and record budget assumptions without model inference."""
from pathlib import Path
import platform

import numpy as np
import torch
import yaml

from smooth_representation_data import AN, OUT, ROOT, read, save, sha256


def main():
    cfg = yaml.safe_load((OUT/'config.lock.yaml').read_text())
    checks = read(OUT/'checks.json')
    manifest = read(OUT/'manifest.json')
    rows = manifest['rows']
    protected = set(read(AN/'masked_center/manifest.json')['holdout_families'])
    protected.update(read(AN/'whole_partial/manifest.json')['internal_holdout_families'])
    spatial = read(AN/'spatial_readout/split_manifest.json')
    protected.update(r['family'] for r in spatial['hold_rows'])
    holdout_spins = set(spatial['hold_spins'])
    split = read(ROOT/cfg['data']['abo_group_split'])['groups']
    permitted = {s for g in split if g['split']=='train' and not g['quarantine'] for s in g['spin_ids']}
    assert all(r['spin'] in permitted and r['spin'] not in holdout_spins
               and r['family'] not in protected and spatial['spin_family'].get(r['spin']) not in protected
               for r in rows if r['source']!='co3d')
    for field in ('sha','group','family'):
        ids = [{r[field] for r in rows if r['role']==role} for role in ('fit','monitor')]
        assert ids[0].isdisjoint(ids[1])
    done = {}
    for arm in cfg['arms']:
        folder = OUT/arm
        checkpoint = folder/'checkpoint.pt'
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        result = read(folder/'pilot.json')
        assert state['step']==cfg['schedule']['pilot_updates_max']==len(result['history'])
        assert state['config_sha']==checks['config_sha'] and state['schedule_sha']==checks['schedule_sha']
        assert state['history']==result['history']
        assert all(torch.isfinite(p).all() for p in state['model'].values())
        assert [r['step'] for r in state['history']]==list(range(1,state['step']+1))
        assert all(r['ab_active']==cfg['arms'][arm].get('smooth_ab',True) for r in state['history'])
        assert set(result['curves'])=={'0','50','100','250'}
        done[arm] = dict(updates=state['step'], checkpoint_sha=sha256(checkpoint),
                         history_and_curves_sha=sha256(folder/'pilot.json'),convergence='unconfirmed')
    code = {p.name:sha256(p) for p in (ROOT/'scripts').glob('*smooth_representation*.py')}
    cache = [read(p) for p in sorted(OUT.glob('cache_*/done.json'))]
    assert all(c['manifest_sha']==sha256(OUT/'manifest.json') for c in cache)
    assert checks['config_sha']==sha256(ROOT/'configs/smooth_representation_v1.yaml')
    assert sha256(OUT/'protocol.lock.md')==sha256(ROOT/'protocols/smooth_representation_v1.md')
    save('receipt.json',dict(arms=done,group_family_hash_disjoint=True,abo_protected_id_overlap=0,
         code_sha=code,protocol_sha=sha256(OUT/'protocol.lock.md'),manifest_sha=sha256(OUT/'manifest.json'),
         power_sha=sha256(OUT/'power.json'),cache=cache,torch=torch.__version__,cuda=torch.version.cuda,
         device=torch.cuda.get_device_name(),python=platform.python_version(),stage='pilot',
         claims={k:'unconfirmed' for k in ['S','I','U','G','P','D_minus_F_downstream']}))

    # A first-pass development infrastructure envelope, without visiting dev pixels.
    clip = read(AN/'instance_aware/hmdb51_lock.json')
    core = read(AN/'core50_local_window.json')['frames']
    with np.load(AN/'frozen_invertible_pilot/fit_features.npz') as prior:
        prior_ids = set(zip(prior['spins'].tolist(),prior['az'].tolist()))
    train_views = {(r['spin'],r['az']) for r in rows if r['source']=='spin'}
    new_gallery = len(prior_ids-train_views)
    frame_plan = dict(multiview_reference_missing=new_gallery, geometry_and_queries_allowance=64*72,
                      core50=core,hmdb51=(clip['eval_clips']+clip['fit_clips'])*8)
    # Independent confirmation has no approved volume; report a unit rate.
    hours_per_frame = sum(c['seconds'] for c in cache)/(len(rows)*3600)
    extra = sum(frame_plan.values())*hours_per_frame
    budget = read(OUT/'gpu_budget.json')
    save('projected_cost.json',dict(training_file='gpu_budget.json',dev_frame_envelope=frame_plan,
         historical_reference_cache_intersection=len(prior_ids & train_views),
         dev_one_shared_feature_pass_gpu_h=extra,cache_measured_gpu_h_per_1000_frames=hours_per_frame*1000,
         projected_train_monitor_and_one_dev_cache_pass=[dict(**r,subtotal_gpu_hours=r['total_gpu_hours']+extra)
                for r in budget['scenarios']],
         notes=['Feature-extraction proxy from train-only cache, including partial teacher extraction; video decode may differ.',
                'Assumes exact crop and index match for intersecting gallery rows; check before reuse.',
                'Probe fitting, scoring, historical baseline misses, uncapped convergence and open external volume are not measured here.']))
    print('Six checkpoints, locks, disjoint units and historical protected IDs verified.')


if __name__=='__main__':
    main()
