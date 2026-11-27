import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "frozen_invertible_pilot"
AN=OUT.parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from train_instance_aware import build_pool,lock_schedule
from pilot_whole_partial import frame_path
from smoothie.data.abo import ROI_AZIMUTHS

def read(p): return json.loads(p.read_text())
def save(name,obj):
    def plain(v):
        if isinstance(v,np.generic): return v.item()
        if isinstance(v,np.ndarray): return v.tolist()
        raise TypeError(type(v))
    with (OUT/name).open('x') as f: json.dump(obj,f,indent=2,default=plain,allow_nan=False)

def layout():
    old=np.load(AN/'abo2000_multiview_diagnosis/features.npz')
    families=old['fit_ids'].tolist()
    pool=build_pool()
    assert set(families)==set(pool['families'])
    sched=lock_schedule(pool)
    spatial=read(AN/'spatial_readout/split_manifest.json')['spin_family']
    rows=read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']
    sq={r['spin_id']:r['square'] for r in rows}
    owners=defaultdict(list)
    eligible=set(families)
    for r in rows:
        s=r['spin_id']
        f=spatial.get(s)
        if f in eligible:
            owners[f].extend((s,a) for a in sorted(map(int,r['passed'])) if a not in ROI_AZIMUTHS and frame_path(s,a).is_file())
    keys=[k for f in families for k in owners[f]]
    assert len(keys)==len(set(keys))==68602 and len(families)==1093
    ends=np.cumsum([len(owners[f]) for f in families])
    with np.load(AN/'abo2000_constrained_linear/fit.npz') as prior:
        assert np.array_equal(ends,prior['ends']) and np.array_equal(families,prior['families'])
    return sched,keys,sq,ends

class Rotations(nn.Module):
    def __init__(self):
        super().__init__()
        def conditioner():
            layer=nn.Sequential(nn.Linear(384,96),nn.SiLU(),nn.Linear(96,192))
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)
            return layer
        self.left=conditioner()
        self.right=conditioner()
    @staticmethod
    def rotate(half,condition,param,sign):
        angle=(sign*.25)*torch.tanh(param(condition*math.sqrt(768)))
        a,b=half[...,0::2],half[...,1::2]
        c,s=angle.cos(),angle.sin()
        return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)
    def forward(self,x,inverse=False):
        a,b=x.chunk(2,dim=-1)
        if inverse:
            a=self.rotate(a,b,self.left,-1)
            b=self.rotate(b,a,self.right,-1)
        else:
            b=self.rotate(b,a,self.right,1)
            a=self.rotate(a,b,self.left,1)
        return torch.cat((a,b),dim=-1)
