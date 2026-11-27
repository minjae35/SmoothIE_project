"""Extract just the sufficient fit means and four dev CLS features for both readouts."""
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "abo2000_multiview_diagnosis"
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from eval_instance_aware_multiview import product_types, unit_mean
from eval_instance_aware_retrieval import load_student
from pilot_whole_partial import official_crop, frame_path
from smoothie.data.abo import ROI_AZIMUTHS
from train_instance_aware import build_pool, encode_chunks

def read(path):
    return json.loads(path.read_text())

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / 'features.npz'
    if output.exists():
        raise FileExistsError(output)
    analysis = OUT.parent
    locked = read(analysis / 'instance_aware/multiview_lock.json')['eval']
    fit = set(build_pool()['families'])
    types = product_types()
    catalog = read(ROOT / 'outputs/smoothie_train/pair_catalog.json')['spins']
    spatial = read(analysis / 'spatial_readout/split_manifest.json')['spin_family']
    squares = {row['spin_id']:row['square'] for row in catalog}
    owners, labels = defaultdict(list), defaultdict(set)
    for row in catalog:
        spin = row['spin_id']
        family = spatial.get(spin)
        if family in fit:
            labels[family].add(types[spin])
            for a in sorted(int(az) for az in row['passed']):
                if a not in ROI_AZIMUTHS and frame_path(spin,a).is_file():
                    owners[family].append((spin,a))
    assert set(owners)==fit and all(len(x)==1 for x in labels.values())
    fit_ids = list(owners)
    fit_keys = [key for fam in fit_ids for key in owners[fam]]
    dev_keys = [(r['spin_id'],az) for r in locked for az in r['views']]
    keys = fit_keys + dev_keys
    assert len(keys)==len(set(keys))==68850 and len(dev_keys)==248 and len(fit)==1093
    assert fit.isdisjoint({r['family'] for r in locked})
    weights = read(analysis/'core50_abo2000_temporal/protocol.json')['checkpoint_sha256']
    models = {}
    for name in ('control','candidate'):
        ckpt = analysis/'abo_only_2000'/f'{name}_step2000.pt'
        with ckpt.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==weights[name]
        model = load_student(ckpt,torch.device('cuda:0'),True)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        models[name] = model

    def crop(key):
        spin, az = key
        return official_crop(spin,az,squares[spin])
    banks = {k:np.empty((len(keys),768),np.float32) for k in models}
    with ThreadPoolExecutor(12) as threads, torch.inference_mode():
        for start in range(0,len(keys),256):
            batch = np.stack(list(threads.map(crop,keys[start:start+256])))
            for name,model in models.items():
                banks[name][start:start+len(batch)] = encode_chunks(model,batch,torch.device('cuda:0'),False).cpu().numpy()
            if start % 16384 == 0:
                print('Encoded paired views',start+len(batch),flush=True)
    result = {'fit_ids':fit_ids,'fit_labels':[next(iter(labels[k])) for k in fit_ids],
              'dev_ids':[r['family'] for r in locked],'dev_labels':[r['product_type'] for r in locked]}
    ends = np.cumsum([len(owners[f]) for f in fit_ids])
    for name,bank in banks.items():
        assert np.allclose(np.linalg.norm(bank,axis=1),1,atol=1e-5)
        result[name+'_fit'] = np.stack([unit_mean(bank[a:b]) for a,b in zip([0,*ends[:-1]],ends)])
        result[name+'_dev'] = bank[len(fit_keys):].reshape(len(locked),4,768)
    with output.open('xb') as f:
        np.savez(f,**result)
if __name__=='__main__':
    main()
