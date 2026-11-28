"""One paired fit on registered frozen CLS features. Invoke from repository root."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'scripts' / 'analysis')]
AN = ROOT / 'outputs/smoothie_analysis'
MAIN = AN / 'smooth_representation_v1/main_seed0'
OUT = AN / 'factorized_cross_reconstruction'
DATA = MAIN / 'data'
OFFSETS = (1, -1, 4, -4, 18, -18)


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(name, data, folder=OUT):
    dest = folder / name
    with dest.with_suffix('.pending').open('w') as f:
        json.dump(data, f, allow_nan=False, indent=2, default=lambda x: x.tolist())
    dest.with_suffix('.pending').replace(dest)


def residual():
    layers = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 768))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class Factorized(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('rotation', torch.linalg.qr(torch.randn(768, 768)).Q)
        self.encoder = residual()
        self.decoder = residual()

    def codes(self, x):
        q = F.normalize(x, dim=-1) @ self.rotation
        return q + self.encoder(q)

    def recover(self, identity, pose):
        h = torch.cat((identity, pose), dim=-1)
        return F.normalize((h + self.decoder(h)) @ self.rotation.T, dim=-1)


def make_schedule(rows):
    families = defaultdict(lambda: defaultdict(dict))
    for i, row in enumerate(rows):
        if row['role']=='fit' and row['source']=='spin':
            families[row['family']][row['spin']][row['az']] = i
    pools = {}
    for fam, sequences in families.items():
        pools[fam] = {d: [(v, seq[(a+d)%72]) for seq in sequences.values()
                          for a,v in seq.items() if (a+d)%72 in seq] for d in OFFSETS}
    rng = np.random.default_rng(0)
    sched = np.empty((1000, 64, 3), dtype='int64')
    for step in range(len(sched)):
        used = set()
        for j in range(64):
            d = OFFSETS[(64*step+j)%6]
            choices = [k for k in pools if k not in used and pools[k][d]]
            fam = rng.choice(choices)
            used.add(fam)
            a,b = pools[fam][d][rng.integers(len(pools[fam][d]))]
            sched[step,j] = a,b,d
    return sched


def load_fit_bank():
    rows = read(DATA/'manifest.json')['rows']
    bank = np.empty((len(rows),768), np.float32)
    end = 0
    for p in sorted(DATA.glob('cache_*/done.json')):
        receipt = read(p)
        assert receipt['manifest_sha']==digest(DATA/'manifest.json')
        assert receipt['tokens_sha']==digest(p.parent/'tokens.npy') and end==receipt['first']
        end = receipt['end']
        bank[receipt['first']:end] = np.load(p.parent/'tokens.npy', mmap_mode='r')[:,0]
    assert end==len(rows)
    return bank, rows


def run_arms(bank, schedule, directory, arms, schedule_sha):
    if any((directory/(arm+'.pt')).exists() for arm in arms):
        raise FileExistsError('Existing trained checkpoint')
    sched = schedule
    torch.manual_seed(0)
    model = Factorized()
    initial = {k:v.clone() for k,v in model.state_dict().items()}
    t = time.monotonic()
    model.cuda()
    x = F.normalize(torch.from_numpy(bank).cuda())
    sched = torch.from_numpy(sched).cuda()
    targets = torch.arange(64, device='cuda')
    for name in arms:
        model.load_state_dict(initial)
        opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
        hist = []
        for k, batch in enumerate(tqdm(sched,desc=name,mininterval=3), 1):
            a,b,d = batch.T
            xa,xb = x[a],x[b]
            ha,hb = model.codes(xa),model.codes(xb)
            ia,pa = ha.split([736,32], -1)
            ib,pb = hb.split([736,32], -1)
            logits = F.normalize(ia) @ F.normalize(ib).T / .1
            id_loss = (F.cross_entropy(logits,targets)+F.cross_entropy(logits.T,targets))/2
            angle = d[:,None]*math.tau/72
            u,v = pa[:,::2],pa[:,1::2]
            rot = torch.stack((angle.cos()*u-angle.sin()*v,angle.sin()*u+angle.cos()*v),-1).flatten(1)
            pose_loss = (1-F.cosine_similarity(rot,pb)).mean()
            aa,bb = (ib,ia) if name=='Proposed' else (ia,ib)
            rec = 1-((model.recover(aa,pa)*xa).sum(1)+(model.recover(bb,pb)*xb).sum(1)).mean()/2
            opt.zero_grad(set_to_none=True)
            if name=='NoRotation':
                total = id_loss + rec
            elif name=='NoIdentity':
                total = pose_loss + rec
            else:
                total = id_loss + pose_loss + rec
            total.backward()
            opt.step()
            if k==1 or k%100==0:
                hist.append([k,*[float(v.detach()) for v in (id_loss,pose_loss,rec)]])
        assert np.isfinite(hist).all()
        torch.save(dict(model=model.state_dict(),step=k,protocol=digest(directory/'protocol.json'),
                        schedule=schedule_sha),directory/(name+'.pt'))
        write(name+'_history.json',hist,directory)
    torch.cuda.synchronize()
    write('fit_time.json',dict(gpu_seconds=time.monotonic()-t,device=torch.cuda.get_device_name(),
                               sampled_rows=int(len(np.unique(schedule[:,:,:2])))),directory)


def train():
    assert (OUT/'protocol.json').is_file()
    if any(OUT.glob('*.pt')):
        raise FileExistsError('Existing trained checkpoint')
    bank, rows = load_fit_bank()
    sched = make_schedule(rows)
    np.save(OUT/'schedule.npy',sched)
    run_arms(bank,sched,OUT,('Control','Proposed'),digest(OUT/'schedule.npy'))


if __name__=='__main__':
    torch.set_num_threads(2)
    train()
