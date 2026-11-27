"""Recover the remaining frozen historical reference features for the fixed scorers."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from cache_smooth_representation_dev import AN,DATA,DEV,ROOT,read,sha256,official_crop,encode_chunks,load_student
from cache_anchor_motion import choose_families,family_rows

def main():
    device=torch.device('cuda')
    rows=family_rows(choose_families()['internal_dev'])
    keys=[(r['spin_id'],a) for r in rows for a in range(72)]
    sq={r['spin_id']:r['square'] for r in read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']}
    sq.update({r['spin_id']:r['square'] for r in rows})
    existing={}
    with np.load(AN/'frozen_invertible_pilot/fit_features.npz') as f:
        ref=list(zip(f['spins'].tolist(),f['az'].tolist()))
        for i,z in zip(f['teacher_indices'],f['teacher']):existing[ref[i]]=z
        ends=f['ends']
    manifest=read(DATA/'manifest.json')['rows']
    for lock in sorted(DATA.glob('cache_*/done.json')):
        c=read(lock);a=np.load(lock.parent/'proposed.npy',mmap_mode='r')
        for i,r in enumerate(manifest[c['first']:c['end']]):
            if r['source']=='spin':existing.setdefault((r['spin'],r['az']),a[i])
    with ThreadPoolExecutor(10) as pool:
        for name,target,path in [('ref_proposed_means',ref,AN/'smooth_distill/proposed.pt'),
                                *[(r+'2000_geometry',keys,AN/'abo_only_2000'/f'{r}_step2000.pt') for r in ('control','candidate')]]:
            final=DEV/(name+'.npy')
            if final.exists():continue
            model=load_student(path,device,target is keys)
            bank=np.empty((len(target),768),np.float32);miss=[]
            for i,k in enumerate(target):
                if target is ref and k in existing:bank[i]=existing[k]
                else:miss.append(i)
            for j in range(0,len(miss),96):
                idx=miss[j:j+96];images=np.stack(list(pool.map(lambda k:official_crop(*k,sq[k[0]]),[target[i] for i in idx])))
                bank[idx]=encode_chunks(model,images,device,False).cpu().numpy()
            if target is ref:
                bank/=np.linalg.norm(bank,axis=1,keepdims=True)
                bank=np.stack([bank[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)])
                bank/=np.linalg.norm(bank,axis=1,keepdims=True)
            with final.with_suffix('.pending').open('wb') as f:np.save(f,bank)
            final.with_suffix('.pending').replace(final)
            print(name,len(miss),sha256(final),flush=True)
if __name__=='__main__':main()
