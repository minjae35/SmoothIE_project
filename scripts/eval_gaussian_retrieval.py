"""One locked, query-only Gaussian noise screen on the existing development splits."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import nct, t
import torch
from torch.nn.functional import normalize

from analyze_core50_trajectory import load_frame
from evaluator_receipts import verify_evaluator_receipt
from cache_anchor_motion import ROOT, retrieval_by_object, sha256
from eval_abo_viewpoint_gap import EXPECTED, FILES
from pilot_smooth_distill import BlockStudent, FROZEN_BLOCKS, normalize_uint8
from pilot_whole_partial import frame_path
from readout_data import list_sequences
from smoothie.data.abo import crop_square, fit_white_canvas
from smoothie.data.core50 import assert_development, development_protocol

AN = ROOT / 'outputs/smoothie_analysis'
OUT = AN / 'gaussian_retrieval_dev'
ARM = ('frozen', 'proposed', 'control')
ABO_BANK = AN / 'smooth_representation_v1/main_seed0/evaluation'
SOURCES = {
    'protocol': ROOT / 'docs/plans/gaussian_retrieval_dev.md',
    'evaluator': Path(__file__), 'split': AN / 'instance_aware/multiview_lock.json',
    'catalog': ROOT / 'outputs/smoothie_train/pair_catalog.json',
    'fit_bank': AN / 'frozen_invertible_pilot/fit_features.npz',
    'labels': AN / 'abo2000_multiview_diagnosis/features.npz',
    **{a: ABO_BANK / f'{a}_reference.npz' for a in ('frozen','proposed')},
}

def read(p):
    return json.loads(p.read_text())

def save(name, obj):
    with (OUT/name).open('x') as f:
        json.dump(obj, f, allow_nan=False)

def core_rows():
    assert_development(development_protocol())
    return [dict(frame=f"s{s['session']}/{s['object_id']}/{p.stem}", path=str(p),
                 object_id=s['object_id'], category=s['category'], session=s['session'])
            for s in list_sequences() for p in s['paths']]

def lock():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=core_rows()
    assert len(rows)==13491 and len({r['object_id'] for r in rows})==15
    save('core_manifest.json',rows)
    save('lock.json',receipt())

def receipt():
    weights={a:sha256(FILES[a]) for a in ARM}
    assert weights==EXPECTED
    return dict(weights=weights, files={k:sha256(p) for k,p in SOURCES.items()},
                core=sha256(OUT/'core_manifest.json'))

def load_models(names):
    models={}
    for a in names:
        net=BlockStudent().cuda().eval()
        if a!='frozen':
            net.load_trainable(torch.load(FILES[a],map_location='cpu',weights_only=True)['trainable'])
        models[a]=net.requires_grad_(False)
    return models

def perturb(key,im):
    seed=int.from_bytes(hashlib.sha256(('SmoothIE-gaussian-v1/'+key).encode()).digest()[:16],'little')
    eps=np.random.Generator(np.random.PCG64(seed)).standard_normal(im.shape,dtype=np.float32)
    return np.rint(255*np.clip(im.astype(np.float32)/255+.08*eps,0,1)).astype(np.uint8)

@torch.inference_mode()
def encode(models,images,verify=False):
    x=normalize_uint8(torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous(),torch.device('cuda'))
    base=next(iter(models.values())).backbone
    prefix=base.prepare_tokens_with_masks(x)
    for block in base.blocks[:FROZEN_BLOCKS]:
        prefix=block(prefix)
    out={}
    for a,model in models.items():
        y=prefix
        for block in model.backbone.blocks[FROZEN_BLOCKS:]:
            y=block(y)
        z=normalize(model.backbone.norm(y)[:,0],dim=-1)
        if verify:
            torch.testing.assert_close(z,normalize(model.encode_cls(x),dim=-1),atol=2e-6,rtol=2e-5)
        out[a]=z.cpu().numpy()
    return out

def extract(items,loader,models,noise=False):
    pieces=defaultdict(list)
    digest=hashlib.sha256()
    def one(item):
        key,im=loader(item)
        return perturb(key,im) if noise else im
    with ThreadPoolExecutor(8) as pool:
        for start in range(0,len(items),48):
            ims=list(pool.map(one,items[start:start+48]))
            for im in ims:
                digest.update(im.tobytes())
            for a,z in encode(models,ims,start==0).items():
                pieces[a].append(z)
    return {a:np.concatenate(chunks) for a,chunks in pieces.items()},digest.hexdigest()

def core_image(r):
    return 'core/'+r['frame'],load_frame(Path(r['path']))

def save_arrays(name,**arrays):
    path=OUT/(name+'.npz')
    with path.with_suffix('.pending').open('wb') as f:
        np.savez(f,**arrays)
    path.with_suffix('.pending').replace(path)

def core():
    rows=read(OUT/'core_manifest.json')
    assert rows==core_rows()
    models=load_models(ARM)
    clean,h=extract(rows,core_image,models)
    qi=[i for i,r in enumerate(rows) if r['session'] in (4,6)]
    noisy,hn=extract([rows[i] for i in qi],core_image,models,True)
    save_arrays('core',**{a+suffix:z for suffix,bank in [('_clean',clean),('_noisy',noisy)] for a,z in bank.items()})
    save('core_inputs.json',dict(clean=h,noisy=hn))

def abo():
    dev=read(SOURCES['split'])['eval']
    catalog=read(SOURCES['catalog'])['spins']
    squares={r['spin_id']:r['square'] for r in catalog}
    with np.load(SOURCES['fit_bank']) as f:
        keys=list(zip(f['spins'].tolist(),f['az'].tolist(),strict=True)); ends=f['ends']
    with np.load(SOURCES['labels']) as f:
        assert f['dev_ids'].tolist()==[r['family'] for r in dev]
        assert set(f['fit_ids']).isdisjoint(f['dev_ids'])
        assert f['dev_labels'].tolist()==[r['product_type'] for r in dev]
    def crop(key):
        spin,az=key
        with Image.open(frame_path(spin,az)) as im:
            x=np.asarray(crop_square(fit_white_canvas(im.convert('RGB')),*squares[spin],224))
        return f'abo/{spin}/{az:02d}',x
    assert len(keys)==ends[-1]==68602 and len(ends)==1093
    ref,hr=extract(keys,crop,load_models(['control']))
    means=np.stack([unit(ref['control'][a:b].mean(0)) for a,b in zip([0,*ends[:-1]],ends,strict=True)])
    q=[(r['spin_id'],a) for r in dev for a in r['views']]
    assert len(q)==248
    models=load_models(ARM)
    clean,h=extract(q,crop,models)
    noisy,hn=extract(q,crop,models,True)
    arr={'control_means':means}
    for a in ARM:
        arr[a+'_clean']=clean[a].reshape(-1,4,768)
        arr[a+'_noisy']=noisy[a].reshape(-1,4,768)
        if a!='control':
            with np.load(SOURCES[a]) as f:
                assert np.min((f['q']*arr[a+'_clean']).sum(-1))>.99999
                arr[a+'_means']=f['means']
    save_arrays('abo',**arr)
    save('abo_inputs.json',dict(clean=h,noisy=hn,control_references=hr))

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def task_units():
    rows=read(OUT/'core_manifest.json')
    obj=sorted({r['object_id'] for r in rows}); qi=np.array([i for i,r in enumerate(rows) if r['session']!=2])
    keys=[r['frame'] for r in rows]; core_scores={}; abo_scores={}
    with np.load(OUT/'core.npz') as bank:
        for a in ARM:
            clean=bank[a+'_clean']; noisy=bank[a+'_noisy']
            delta=1-(clean[qi].astype(float)*noisy).sum(-1)
            units={'drift':[float(np.mean([delta[[k for k,i in enumerate(qi) if rows[i]['object_id']==o and rows[i]['session']==s]].mean() for s in (4,6)])) for o in obj]}
            for condition in ('clean','noisy'):
                z=clean.copy()
                if condition=='noisy':z[qi]=noisy
                scores=retrieval_by_object(dict(zip(keys,z,strict=True)),rows)
                for k in ('mAP','recall_at_1'):
                    units[k+'_'+condition]=[scores[o][k] for o in obj]
            core_scores[a]=units
    with np.load(OUT/'abo.npz') as bank,np.load(SOURCES['labels']) as f:
        labels=f['fit_labels']; cats=np.unique(labels); truth=f['dev_labels']
        for a in ARM:
            means=bank[a+'_means']
            prot=unit(np.stack([means[labels==c].mean(0) for c in cats]))
            units={}
            for condition in ('clean','noisy'):
                z=bank[a+'_'+condition]
                pred=cats[(z@prot.T).mean(1).argmax(1)]
                units['accuracy_'+condition]=(pred==truth).astype(float).tolist()
            units['drift']=(1-(bank[a+'_clean'].astype(float)*bank[a+'_noisy']).sum(-1)).mean(1).tolist()
            abo_scores[a]=units
        return dict(core=dict(ids=obj,scores=core_scores),abo=dict(ids=f['dev_ids'].tolist(),
                    labels=truth.tolist(),scores=abo_scores))

def summarize(task):
    n=len(task['ids'])
    groups=[np.arange(n)]
    if 'labels' in task:
        labels=np.array(task['labels']);groups=[np.flatnonzero(labels==c) for c in np.unique(labels)]
    rng=np.random.default_rng(0)
    draws=[rng.choice(g,(10000,len(g))) for g in groups]
    def estimate(v):
        point=float(np.mean([v[g].mean() for g in groups]))
        boot=np.mean([v[d].mean(1) for d in draws],axis=0)
        return dict(point=point,ci95=np.quantile(boot,[.025,.975]).tolist(),lower95=float(np.quantile(boot,.05)))
    tables={}
    for a,units in task['scores'].items():
        x={k:np.array(v) for k,v in units.items()}
        for k in units:
            if k.endswith('_clean'):
                m=k[:-6];x[m+'_loss']=x[k]-x[m+'_noisy']
        tables[a]=x
    contrasts={}
    for base in ('frozen','control'):
        contrasts[base]={}
        for k,v in tables['proposed'].items():
            delta=v-tables[base][k]
            if k.endswith('_loss'):
                delta=-delta  # positive = smaller performance loss for Proposed
            effect=estimate(delta);effect['paired_sd']=float(delta.std(ddof=1))
            contrasts[base][k]=effect
    return dict(absolute={a:{k:estimate(v) for k,v in x.items()} for a,x in tables.items()},contrasts=contrasts)

def score():
    if (OUT/'results.json').exists():raise FileExistsError('Already scored')
    raw=task_units()
    res={k:summarize(v) for k,v in raw.items()}
    save('units.json',raw)
    res['joint_pass']=all(
        x['mAP_noisy']['ci95'][0]>.005 and x['mAP_loss']['ci95'][0]>0 and
        x['recall_at_1_noisy']['lower95']>-.005 for x in res['core']['contrasts'].values())
    res['power_assumptions']={str(sd):float(nct.sf(t.ppf(.975,14),14,.005*np.sqrt(15)/sd))
                              for sd in [.005,.010,.020]}
    save('results.json',res)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['lock','core','abo','score'])
    phase=parser.parse_args().phase
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    if phase!='lock':
        verify_evaluator_receipt(read(OUT/'lock.json'), receipt())
    {'lock':lock,'core':core,'abo':abo,'score':score}[phase]()
