import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "abo2000_constrained_linear"
AN = OUT.parent
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts')]
from eval_instance_aware_retrieval import load_student
from train_instance_aware import FourBlockStudent, encode_chunks
from cache_anchor_motion import sha256

ABO = AN/'abo_only_2000'
OLD = AN/'abo2000_multiview_diagnosis'
LOCK = AN/'instance_aware/multiview_lock.json'
ROLES = ('control','candidate')
DEVICE = torch.device('cuda:0')
def read(p):
    return json.loads(p.read_text())

def write(p, data):
    with p.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')

def load(role):
    if role=='frozen':
        model=FourBlockStudent().to(DEVICE).eval()
        model.requires_grad_(False)
    elif role=='proposed':
        model=load_student(AN/'smooth_distill/proposed.pt',DEVICE,False)
    else:
        path=ABO/f'{role}_step2000.pt'
        assert sha256(path)==read(AN/'core50_abo2000_temporal/protocol.json')['checkpoint_sha256'][role]
        model=load_student(path,DEVICE,True)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    return model

def encode(keys,loader,roles):
    models={name:load(name) for name in roles}
    banks={name:np.empty((len(keys),768),np.float32) for name in roles}
    with ThreadPoolExecutor(12) as pool,torch.inference_mode():
        for start in range(0,len(keys),256):
            batch=np.stack(list(pool.map(loader,keys[start:start+256])))
            for name,model in models.items():
                banks[name][start:start+len(batch)]=encode_chunks(model,batch,DEVICE,False).cpu().numpy()
            if start%16384==0:
                print('encoded',start+len(batch),'/',len(keys),flush=True)
    assert all(np.allclose(np.linalg.norm(b,axis=1),1,atol=1e-5) for b in banks.values())
    return banks

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def apply_map(bank,role):
    with np.load(OUT/f'{role}_map.npz') as p:
        return unit(bank@p['W']+p['b'])
