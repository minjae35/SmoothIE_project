"""Build model-independent inputs for the three fixed development tasks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from prepare_smooth_representation_main import DATA, DEST, PILOT
from smooth_representation_data import AN, ROOT, read, sha256, FourBlockStudent, normalize_uint8, official_crop
from cache_anchor_motion import choose_families, family_rows
from readout_data import list_sequences
from analyze_core50_trajectory import load_frame
from eval_instance_aware_hmdb51 import load_train, locate, grab
from eval_instance_aware_retrieval import load_student
from train_instance_aware import encode_chunks
from smoothie.data.core50 import assert_development, development_protocol

DEV=DEST/'dev_inputs'

@torch.inference_mode()
def main():
    DEV.mkdir(exist_ok=True)
    device=torch.device('cuda:0')
    model=FourBlockStudent().to(device).eval().requires_grad_(False).backbone
    torch.backends.cuda.matmul.allow_tf32=False
    def features(images):
        x=normalize_uint8(torch.from_numpy(images).permute(0,3,1,2),device)
        v=model.forward_features(x)
        p=v['x_norm_patchtokens'].reshape(-1,2,8,2,8,768).mean((2,4)).reshape(-1,4,768)
        return F.normalize(torch.cat([v['x_norm_clstoken'][:,None],p],1).float(),dim=-1).cpu().numpy()
    manifest=read(DATA/'manifest.json')['rows']
    banks={}
    for lock in sorted(DATA.glob('cache_*/done.json')):
        c=read(lock);a=np.load(lock.parent/'tokens.npy',mmap_mode='r')
        for j,r in enumerate(manifest[c['first']:c['end']]):
            if r['source']=='spin':banks[r['spin'],r['az']]=(a,j)
    sq={r['spin_id']:r['square'] for r in read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']}
    rows=family_rows(choose_families()['internal_dev'])
    assert len(rows)==64
    split=read(ROOT/'outputs/abo_prep/split.json')['groups']
    allowed={s for g in split if g['split']=='train' for s in g['spin_ids']}
    with np.load(AN/'frozen_invertible_pilot/fit_features.npz') as f:
        keys=list(zip(f['spins'].tolist(),f['az'].tolist()));assert len(keys)==68602
    sq.update({r['spin_id']:r['square'] for r in rows})
    assert all(s in allowed for s,a in keys) and all(r['spin_id'] in allowed for r in rows)
    def crop(k):return official_crop(k[0],k[1],sq[k[0]])
    def save_table(name,keys,loader,previous):
        path=DEV/(name+'.npy')
        if path.exists():return
        tmp=path.with_suffix('.pending')
        out=np.lib.format.open_memmap(tmp,'w+',dtype='float16',shape=(len(keys),5,768))
        misses=[]
        for j,k in enumerate(keys):
            if k in previous:
                a,i=previous[k];out[j]=a[i]
            else:misses.append(j)
        with ThreadPoolExecutor(10) as pool:
            for pos in range(0,len(misses),80):
                ix=misses[pos:pos+80];images=np.stack(list(pool.map(loader,[keys[j] for j in ix])))
                out[ix]=features(images)
        out.flush();tmp.replace(path)
        print(name,len(keys),'reused',len(keys)-len(misses),flush=True)
    save_table('reference',keys,crop,banks)
    save_table('geometry',[(r['spin_id'],a) for r in rows for a in range(72)],crop,{})
    assert_development(development_protocol())
    paths=[p for s in list_sequences() for p in s['paths']]
    assert len(paths)==13491
    save_table('core',paths,load_frame,{})
    lock=read(AN/'instance_aware/hmdb51_lock.json')
    ordered=lock['fit']+lock['eval']; items=load_train(); locate(items)
    allowed={(r['class'],r['filename']):r for r in items}
    rows=[allowed[r['class'],r['filename']] for r in ordered]
    assert len(rows)==3570 and all(r['source']==v['source'] for r,v in zip(rows,ordered))
    names=['video','video_proposed','video_control2000','video_candidate2000']
    if not all((DEV/(n+'.npy')).exists() for n in names):
        old_paths=[AN/'smooth_distill/proposed.pt']+[AN/'abo_only_2000'/f'{r}_step2000.pt' for r in ('control','candidate')]
        refs=[load_student(p,device,i>0) for i,p in enumerate(old_paths)]
        arrays=[np.lib.format.open_memmap(DEV/(n+'.pending'),'w+',dtype='float16' if i==0 else 'float32',
                    shape=(len(rows)*8,5,768) if i==0 else (len(rows)*8,768)) for i,n in enumerate(names)]
        import cv2
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(6) as pool:
            for start in range(0,len(rows),8):
                clips=list(pool.map(grab,[r['path'] for r in rows[start:start+8]]))
                assert all(len(images)==8 for _,images,_ in clips)
                images=np.concatenate([images for _,images,_ in clips])
                sl=slice(start*8,start*8+len(images))
                arrays[0][sl]=features(images)
                for a,m in zip(arrays[1:],refs):a[sl]=encode_chunks(m,images,device,False).cpu().numpy()
        for a,n in zip(arrays,names):a.flush();(DEV/(n+'.pending')).replace(DEV/(n+'.npy'))
    index={p.stem:dict(sha256=sha256(p),shape=np.load(p,mmap_mode='r').shape) for p in sorted(DEV.glob('*.npy'))}
    (DEV/'verified.json').write_text(json.dumps(index))
    print(index,flush=True)
if __name__=='__main__':main()
