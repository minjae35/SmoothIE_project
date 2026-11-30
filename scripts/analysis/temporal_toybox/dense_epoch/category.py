"""Endpoint-only ABO development category guard, sharing the frozen prefix across models."""
import argparse
import copy
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from data import OUT, ROOT, STEPS
from run import fresh, write_json
from smoothie.models.smoothie import normalize_uint8
sys.path.insert(0,str(ROOT/'scripts'))
from eval_smooth_representation_main import family_flags, unit

LOCK=json.loads((ROOT/'outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
CACHE='/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache/'
ARMS=('frozen','C','L','N')


def indexes():
    return np.unique(np.concatenate([np.concatenate(LOCK[k]) for k in ('fit_indices','cat_indices')]))


@torch.inference_mode()
def shard(index):
    torch.set_num_threads(1)
    model,_=fresh()
    bb=model.backbone
    tails={}
    for arm in ARMS:
        if arm!='frozen':
            state=torch.load(OUT/arm/f'step_{STEPS:05d}.pt',map_location='cpu',weights_only=False)
            assert state['step']==STEPS
            model.load_lora_state(state['model'])
        tails[arm]=copy.deepcopy(bb.blocks[8:])
    ix=np.array_split(indexes(),2)[index]
    rgb=np.load(CACHE+'real_rgb.npy',mmap_mode='r')
    valid=np.load(CACHE+'real_valid.npy',mmap_mode='r')
    banks={arm:np.empty((len(ix),768),dtype='f') for arm in ARMS}
    for start in range(0,len(ix),32):
        ids=ix[start:start+32]
        im=normalize_uint8(torch.from_numpy(rgb[ids]).cuda().permute(0,3,1,2),'cuda')
        mask=torch.from_numpy(valid[ids]).cuda().flatten(1)[:,:,None]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=bb.prepare_tokens_with_masks(im)
            for block in bb.blocks[:8]:
                x=block(x)
        for arm,tail in tails.items():
            y=x
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for block in tail:
                    y=block(y)
                patches=bb.norm(y)[:,1:].float()
            banks[arm][start:start+len(ids)]=F.normalize((F.normalize(patches,dim=-1)*mask).sum(1),dim=-1).cpu().numpy()
    with (OUT/f'category_features_{index}.npz').open('xb') as f:
        np.savez(f,indices=ix,**banks)


def summary():
    shards=[np.load(OUT/f'category_features_{i}.npz') for i in range(2)]
    ix=np.concatenate([s['indices'] for s in shards])
    assert np.array_equal(ix,indexes())
    groups=[np.searchsorted(ix,idx) for idx in LOCK['fit_indices']]
    queries=np.searchsorted(ix,LOCK['cat_indices'])
    labels=np.array([r['product_type'] for r in LOCK['cat']])
    cats=np.unique(labels)
    result={}
    flags={}
    for arm in ARMS:
        values=np.concatenate([s[arm] for s in shards])
        means=unit(np.stack([values[g].astype('d').mean(0) for g in groups]))
        correct=family_flags(labels,np.asarray(LOCK['fit_labels']),means,values[queries].astype('d'))['category']
        flags[arm]=correct
        result[arm]=dict(macro=np.mean([correct[labels==c].mean() for c in cats]),correct=correct.tolist())
    stored=json.loads((ROOT/'outputs/smoothie_analysis/temporal_toybox/evaluation.json').read_text())['development']['frozen']['macro_category']
    assert abs(result['frozen']['macro']-stored)<.002
    rng=np.random.default_rng(0)
    boot=[]
    for c in cats:
        idx=np.where(labels==c)[0]
        draws=rng.choice(idx,(10000,len(idx)))
        boot.append((flags['L']-flags['frozen'])[draws].mean(1))
    result['L_minus_frozen_lower_95']=float(np.quantile(np.mean(boot,axis=0),.05))
    write_json(OUT/'category.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['0','1','summary'])
    args=ap.parse_args()
    if args.action=='summary':
        summary()
    else:
        shard(int(args.action))
