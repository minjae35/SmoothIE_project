"""Encode each needed frame once per fixed model, save reference means and query vectors."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "icubworld_multiview"
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from eval_instance_aware_retrieval import load_student
from train_instance_aware import FourBlockStudent,encode_chunks
from prepare import DATA

def crop(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BICUBIC))

def main():
    role=sys.argv[1]
    device=torch.device(sys.argv[2])
    rows=json.loads((OUT/'manifest.json').read_text())
    if role=='frozen':
        model=FourBlockStudent().to(device)
    elif role=='proposed':
        model=load_student(OUT.parent/'smooth_distill/proposed.pt',device,False)
    else:
        assert role in ('candidate','control')
        model=load_student(OUT.parent/'abo_only_2000'/f'{role}_step2000.pt',device,True)
    model.eval().requires_grad_(False)
    paths=[DATA/r['path']/f for r in rows for f in r['files']]
    assert len(paths)==len(set(paths))
    result=[]
    with torch.inference_mode(), ThreadPoolExecutor(8) as pool:
        for a in range(0,len(paths),256):
            batch=np.stack(list(pool.map(crop,paths[a:a+256])))
            result.append(encode_chunks(model,batch,device,False).cpu().numpy())
    vectors=np.concatenate(result)
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=2e-5)
    off=0
    banks={}
    for i,r in enumerate(rows):
        arr=vectors[off:off+len(r['files'])]
        off+=len(arr)
        if r['reference']:
            mean=arr.astype('float64').mean(0)
            arr=mean/np.linalg.norm(mean)
        banks[str(i)]=arr
    assert off==len(paths)
    with (OUT/f'{role}.npz').open('xb') as f:
        np.savez(f,**banks)
    print(role,len(paths),flush=True)
if __name__=='__main__':
    main()
