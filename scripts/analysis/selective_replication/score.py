"""Run the unchanged NAVI, ABO and CORe50 readouts in seed-isolated paths."""
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE/'selective_seed0'))
import dev_eval as dev
import numpy as np
import torch

ROOT = dev.ROOT
ANALYSIS = ROOT/'outputs/smoothie_analysis'
SEED = int(os.environ['SMOOTHIE_REPL_SEED'])
RUN = ANALYSIS/'selective_replication'/f'seed{SEED}'
ARMS = ['control','local','global']

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def old_module(folder, name):
    sys.path.insert(0,str(BASE/folder))
    spec = importlib.util.spec_from_file_location(folder+'_'+name, BASE/folder/(name+'.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def link(source, target):
    assert source.is_file()
    if not target.exists():
        target.symlink_to(source)
    assert target.resolve() == source.resolve()

@torch.inference_mode()
def real_scores(cache,lock):
    # Identical RGB pass, pooling and downstream readout calls as dev_eval.real.
    # Only the user-requested endpoints are run.
    rgb=np.load(cache/'real_rgb.npy',mmap_mode='r')
    mask=np.load(cache/'real_valid.npy',mmap_mode='r')
    banks={k:np.lib.format.open_memmap(cache/(k+'_pooled.npy'),mode='w+',dtype='f',shape=(len(rgb),768)) for k in ARMS}
    group=dev.Endpoints(ARMS)
    for a in range(0,len(rgb),32):
        sl=slice(a,a+32)
        v=torch.from_numpy(mask[sl].copy()).cuda()
        for k,tok in group.features(torch.from_numpy(rgb[sl].copy()).cuda()):
            banks[k][sl]=dev.pooled(tok,v).cpu().numpy()
    labels=np.array([r['product_type'] for r in lock['cat']])
    for arm,z in banks.items():
        z.flush()
        means=dev.unit(np.stack([z[idx].astype('d').mean(0) for idx in lock['fit_indices']]))
        flags=dev.family_flags(labels,np.array(lock['fit_labels']),means,z[lock['cat_indices']].astype('d'))
        view=dev.pose(lock['pose_rows'],z[lock['pose_indices']].astype('d'))
        core=lock['core']
        retrieval=dev.retrieval_by_object(dict(zip((r['frame'] for r in core),z[len(lock['abo']):],strict=True)),core)
        dev.write(RUN/arm/'real_scores.json',dict(category_by_family=flags['category'].tolist(),
              nearest_by_family=flags['nearest'].tolist(),
              macro_category=float(np.mean([flags['category'][labels==c].mean() for c in np.unique(labels)])),
              pose_mae_by_family=view,pose_mae=float(np.mean(view)),core=retrieval,
              core_map=float(np.mean([r['mAP'] for r in retrieval.values()])),
              core_r1=float(np.mean([r['recall_at_1'] for r in retrieval.values()]))))

def run(task):
    begin=time.time()
    shared=ANALYSIS/'selective_seed0'
    dev.OUT=RUN
    cache=dev.DATA.parent/f'selective_replication_cache_seed{SEED}'
    cache.mkdir(exist_ok=True)
    for filename in ('real_rgb.npy','real_valid.npy'):
        link(dev.DATA/filename,cache/filename)
    link(shared/'dev_lock.json',RUN/'dev_lock.json')
    patch=read(ANALYSIS/'core50_patch_retrieval/protocol.json')
    assert sha(RUN/'dev_lock.json')==patch['dev_lock_sha256']
    weights={arm:sha(RUN/arm/'checkpoint.pt') for arm in ARMS}
    for arm in ARMS:
        ck=torch.load(RUN/arm/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert (ck['arm'],ck['seed'],ck['step'])==(arm,SEED,10000)
    if task=='real':
        real_scores(cache,read(RUN/'dev_lock.json'))
    elif task=='navi':
        prior=ANALYSIS/'navi_external_seed0'
        cfg=read(prior/'protocol.json')
        assert sha(dev.WORK/'panel_correspondences.npz')==cfg['geometry_sha256']
        cfg.update(seed=SEED,template_sha256=sha(prior/'protocol.json'),weights={**cfg['weights'],**weights})
        mod=old_module('navi_external_seed0','evaluate')
        mod.TRAIN=RUN
        mod.OUT=RUN/'navi'
        mod.OUT.mkdir(exist_ok=True)
        dev.write(mod.OUT/'protocol.json',cfg)
        mod.run(ARMS)
        comp=old_module('navi_external_seed0','compare')
        comp.OUT=mod.OUT
        for arm in ARMS:
            comp.aggregate(cfg,arm)
    elif task=='patch':
        mod=old_module('core50_patch_retrieval','evaluate')
        mod.DATA=cache
        mod.PREV=RUN
        mod.OUT=RUN/'patch'
        mod.OUT.mkdir(exist_ok=True)
        patch.update(seed=SEED,template_sha256=sha(ANALYSIS/'core50_patch_retrieval/protocol.json'),
                     checkpoint_sha256={**patch['checkpoint_sha256'],**weights},
                     baseline_sha256={arm:sha(RUN/arm/'real_scores.json') for arm in ARMS},
                     original_decision='seed 0 5/6; replication only')
        dev.write(mod.OUT/'protocol.json',patch)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        for arm in ARMS:
            mod.run(arm)
    else:
        raise ValueError(task)
    dev.write(RUN/f'{task}_time.json',dict(begin=begin,end=time.time(),stage=task,models=ARMS,seed=SEED,weights=weights))

if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
