"""Frozen DINO prefix, fixed patch readout and shared production batch packing."""
from pathlib import Path
import copy, hashlib, json, sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/analysis/object_crop')]
from smoothie.models.lora_student import LoRAStudent
from smoothie.models.smoothie import normalize_uint8
from training_data import PreparedData
from common import MANIFEST,WORK
import os
SEED=int(os.environ['SMOOTHIE_REPL_SEED'])
assert SEED in (1,2)
OUT=ROOT/'outputs/smoothie_analysis/selective_replication'/f'seed{SEED}'

def write(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=1,allow_nan=False));tmp.replace(p)

class Model:
    def __init__(self):
        torch.manual_seed(SEED)
        self.net=LoRAStudent(rank=4,alpha=4,adapted_blocks=4).eval().cuda()
        self.bb=self.net.backbone
        self.params=self.net.trainable_parameters()
        assert sum(v.numel() for v in self.params)==49152

    def features(self,rgb,teacher=False):
        image=normalize_uint8(rgb.permute(0,3,1,2),'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            with torch.no_grad():
                x=self.bb.prepare_tokens_with_masks(image)
                for b in self.bb.blocks[:8]:x=b(x)
                frozen=None
                if teacher:
                    frozen=x
                    # Original QKV, without the trainable adapters. Same prefix and precision.
                    for b in self.bb.blocks[8:]:
                        wrapper=b.attn.qkv;b.attn.qkv=wrapper.qkv
                        try:frozen=b(frozen)
                        finally:b.attn.qkv=wrapper
                    frozen=self.bb.norm(frozen)[:,1:].float()
            for b in self.bb.blocks[8:]:x=b(x)
            return self.bb.norm(x)[:,1:].float(),frozen

def pooled(tok,valid):
    unit=F.normalize(tok,dim=-1)
    return F.normalize((unit*valid.flatten(1)[:,:,None]).sum(1),dim=-1)

def sample(tok,images,uv):
    # Bilinear grid_sample, align_corners=False and zero padding at patch-grid borders.
    pos=uv/14-.5;lower=pos.floor().long(); frac=pos-lower
    bank=tok.reshape(-1,tok.shape[-1]); result=0
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        x=lower[:,0]+dx;y=lower[:,1]+dy
        valid=(x>=0)&(x<24)&(y>=0)&(y<24)
        weight=(frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])
        result=result+bank[images*576+y.clamp(0,23)*24+x.clamp(0,23)]*(valid*weight)[:,None]
    return F.normalize(result,dim=-1)

def packed(batch):
    obs=[(i,r) for i,o in enumerate(batch) for r in o['relations']]
    n=np.array([len(r['xy']) for i,r in obs]); starts=np.r_[0,n.cumsum()]
    valid=np.array([r['ranking_valid'].sum() for i,r in obs]).reshape(4,2,2)
    # Equal available objects, then angles, directions, and queries.
    directed=valid>0; angle=directed.any(2); active=angle.any(1)
    denom=(max(1,active.sum())*angle.sum(1).clip(1)[:,None,None]
          *directed.sum(2).clip(1)[:,:,None]*valid.clip(1))
    small=np.array([o['smoothness_pair_valid'] for o in batch])
    raw=np.concatenate([r['xy'] for i,r in obs])
    neighbors=np.full((len(raw),64),-1,'i4');rw=[];lw=[]
    for k,(i,r) in enumerate(obs):
        a,b=starts[k:k+2];pos=neighbors[a:b]
        pos[:,:32]=np.where(r['neg']>=0,r['neg'].astype('i4')+a,-1)
        cross=r['cross_negative'];dest=pos[:,32:]
        for other in range(4):
            hits=cross[:,:,0]==other
            if not hits.any():continue
            j=4*other+k%4
            targets=np.ascontiguousarray(obs[j][1]['xy'][:,2:]).view('u8').ravel()
            keys=np.ascontiguousarray(cross[hits][:,2:]).view('u8').ravel()
            order=targets.argsort(); idx=order[np.searchsorted(targets[order],keys)]
            assert np.array_equal(targets[idx],keys)
            dest[hits]=starts[j]+idx
        rw.append(r['ranking_valid']/denom.flat[k])
        v=small[i] and r['delta']==5
        lw.append(np.full(n[k],1/(max(1,small.sum())*2*max(1,n[k])) if v else 0))
    ids=lambda key:np.repeat([i*3+r[key] for i,r in obs],n)
    data=dict(rgb=np.concatenate([o['rgb'] for o in batch]),valid=np.concatenate([o['valid_patches'] for o in batch]),
              xy=raw,src=ids('source'),tgt=ids('target'),neg=neighbors,rank_weight=np.concatenate(rw).astype('f'),
              local_weight=np.concatenate(lw).astype('f'),small=small)
    return {k:torch.from_numpy(v) for k,v in data.items()}

class Inputs(torch.utils.data.Dataset):
    def __init__(self,start=0,stop=10000):self.reader=PreparedData(SEED);self.start=start;self.stop=stop
    def __len__(self):return self.stop-self.start
    def __getitem__(self,i):return packed(self.reader[self.start+i])

def objective(model,data):
    tok,fz=model.features(data['rgb'],True)
    mask=data['valid'].flatten(1)
    h=F.normalize(tok,dim=-1);teacher=F.normalize(fz,dim=-1)
    anchor=((1-(h*teacher).sum(-1)-.2).relu()*mask).sum(1).div(mask.sum(1).clamp_min(1)).mean()
    g=pooled(tok,mask).reshape(4,3,-1);sm=data['small']
    global_loss=(((g[:,0]-g[:,1])**2).sum(1)*sm).sum()/sm.sum().clamp_min(1)
    uv=data['xy'];s=sample(tok,data['src'],uv[:,:2]);t=sample(tok,data['tgt'],uv[:,2:])
    local=(((s-t)**2).sum(1)*data['local_weight']).sum()
    ne=data['neg'].long();positive=(s*t).sum(1)
    sim=s@t.T
    negative=sim.gather(1,ne.clamp_min(0)).masked_fill(ne<0,-torch.inf)
    logits=torch.cat((positive[:,None],negative),1)/.1
    ranking=((torch.logsumexp(logits,1)-logits[:,0])*data['rank_weight']).sum()
    return ranking+.2*anchor,local,global_loss,ranking,anchor

def digest(data):
    h=hashlib.sha256()
    for k,v in data.items():h.update(k.encode());h.update(v.numpy().tobytes())
    return h.hexdigest()

def init_hash(net):
    h=hashlib.sha256()
    for k,v in net.lora_state().items():h.update(k.encode());h.update(v.numpy().tobytes())
    return h.hexdigest()
