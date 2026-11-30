"""Seeded one-pass schedules with distinct objects and shared window augmentation."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/'outputs/smoothie_analysis/toybox_epoch1'
DATA = Path('/workspace/datasets/toybox_restore')
FIT = ROOT/'outputs/smoothie_analysis/temporal_toybox/clips.json'
DEV = ROOT/'outputs/smoothie_analysis/toybox_external'
STEPS = 5837


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(epoch=0):
    rows=json.loads(FIT.read_text())['clips']
    objects=defaultdict(list)
    offset=0
    for row in rows:
        n=len(row['frames'])
        obj=(row['category'],row['object_id'])
        objects[obj].extend(range(offset+4,offset+n-4))
        offset+=n
    rng=np.random.default_rng([0,epoch,3214])
    chunks=[]
    for category in sorted({c for c,_ in objects}):
        keys=sorted(k for k in objects if k[0]==category)
        for k in rng.permutation(len(keys)):
            chunks.extend(rng.permutation(objects[keys[k]]))
    assert len(set(chunks))==len(chunks)==93388
    groups=np.pad(chunks,(0,STEPS*16-len(chunks)),constant_values=-1).reshape(16,STEPS).T
    groups=groups[rng.permutation(STEPS)]
    groups=np.take_along_axis(groups,rng.random(groups.shape).argsort(1),axis=1)
    labels=np.full(offset,-1)
    categories=np.full(offset,-1)
    for i,(key,centers) in enumerate(sorted(objects.items())):
        labels[centers]=i
        categories[centers]=i//21
    for group in groups:
        g=group[group>=0]
        assert len(set(labels[g]))==len(g) and np.bincount(categories[g],minlength=4).min()>=2
    # Exactly balanced sign combinations, rotating across successive epochs.
    base=np.sort(chunks)
    phase=np.random.default_rng(418).permutation(len(base))%4
    signs=np.zeros((offset,2),dtype=np.int8)
    code=(phase+epoch)%4
    signs[base]=np.stack((2*(code//2)-1,2*(code%2)-1),axis=1)
    return groups,signs


class Batches:
    def __init__(self,epoch=0):
        self.epoch=epoch
        self.groups,self.signs=schedule(epoch)
        self.pixels=np.load(DATA/'rgb.npy',mmap_mode='r')
        assert self.pixels.shape==(99428,336,336,3)

    def load(self,index):
        centers=self.groups[index]
        centers=centers[centers>=0]
        s,u=self.signs[centers].astype('int64').T
        picks=centers[:,None]+np.stack([0*s,4*s,u,3*u],axis=1)
        rgb=torch.from_numpy(self.pixels[picks.reshape(-1)]).cuda().permute(0,3,1,2).float()
        # Shared square crop for four roles, independent frame-wise brightness and contrast.
        rng=np.random.default_rng([515,0,self.epoch,index])
        size=np.sqrt(rng.uniform(.5,1,len(centers))).astype('float32')
        xy=rng.uniform(-1,1,(len(size),2)).astype('float32')*(1-size[:,None])
        affine=np.zeros((len(size),2,3),dtype='float32')
        affine[:,0,0]=affine[:,1,1]=size
        affine[:,:,2]=xy
        grid=F.affine_grid(torch.from_numpy(affine.repeat(4,axis=0)).cuda(),rgb.shape,align_corners=False)
        rgb=F.grid_sample(rgb,grid,mode='bilinear',padding_mode='border',align_corners=False)
        def factors():
            return torch.from_numpy(rng.uniform(.9,1.1,(len(rgb),1,1,1)).astype('float32')).cuda()
        rgb=((rgb-127.5)*factors()+127.5)*factors()
        return rgb.clamp_(0,255).round_().byte().permute(0,2,3,1)


if __name__=='__main__':
    groups,signs=schedule()
    frame_idx=groups[groups>=0]
    s,u=signs[frame_idx].astype('int64').T
    roles=frame_idx[:,None]+np.stack([0*s,4*s,u,3*u],axis=1)
    print(json.dumps(dict(steps=len(groups),centers=len(frame_idx),unique_frames=len(np.unique(roles)),
        groups15=int(np.sum((groups>=0).sum(1)==15)),signs=np.unique(signs[frame_idx],axis=0,return_counts=True)[1].tolist())))
