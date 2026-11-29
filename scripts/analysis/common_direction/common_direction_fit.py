"""Frozen-C common direction pilot, launched only through its budgeted parent."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from tqdm import tqdm

from formation_ssl import FormationEncoder
from formation_batches import MEAN, STD
from eval_smooth_representation_main import unit
from pilot_whole_partial import official_crop

ROOT = Path(__file__).resolve().parents[3]
AN = ROOT/'outputs/smoothie_analysis'
PREV = AN/'formation_ssl_ms_exploratory'
EV = PREV/'evaluation'
OUT = AN/'common_direction_pilot'
ARMS = ('Control','Proposed')
STEPS = (0,256,512,768,1024)
MAIN = AN/'smooth_representation_v1/main_seed0'


def read(path):
    return json.loads(path.read_text())


def write(name,data):
    tmp=(OUT/name).with_suffix('.pending')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(OUT/name)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(768,64,bias=False)
        self.up = nn.Linear(64,768,bias=False)
        nn.init.normal_(self.up.weight,std=.001)

    def forward(self,z):
        return F.normalize(z+self.up(self.down(z)),dim=-1)


def fit_inputs():
    lock=read(PREV/'data_lock.json')
    bank=PREV/'abo_cpu_cache'
    rec=read(bank/'receipt.json')
    src=MAIN/'data/manifest.json'
    assert sha(src)==rec['source_sha']
    for name,key in [('fit128.npy','crop_sha'),('ids.npy','ids_sha')]:
        assert sha(bank/name)==rec[key]
    assert sha(PREV/'abo_fit_windows.json')==rec['windows_sha']==lock['files']['abo_fit_windows.json']
    assert sha(PREV/'C.pt')==lock['files']['C.pt']
    rows=read(src)['rows']
    ids=np.load(bank/'ids.npy')
    lookup={int(i):j for j,i in enumerate(ids)}
    slots={(rows[i]['spin'],rows[i]['az']):int(i) for i in ids}
    q=set(read(MAIN/'dev_readout_lock.json')['families'])
    excluded=q|set(read(MAIN/'gallery_independence.json')['graphs']['reviewed']['connected_reference_families'])
    windows=read(PREV/'abo_fit_windows.json')
    manifest=[]; packed=[]
    for number,w in enumerate(windows):
        r=rows[w['slots'][2]]
        far=slots.get((r['spin'],(r['az']+18)%72))
        if far is None or w['family'] in excluded:
            continue
        six=[*w['slots'],far]
        assert all(rows[i]['role']=='fit' and rows[i]['source']=='spin' and
                   rows[i]['spin']==r['spin'] and rows[i]['family']==w['family'] and
                   rows[i]['group']==w['group'] for i in six)
        manifest.append(dict(index=number,group=w['group'],family=w['family'],slots=six))
        packed.append([lookup[i] for i in six])
    assert len(manifest)>0
    write('fit_manifest.json',manifest)
    return manifest,np.array(packed),np.load(bank/'fit128.npy',mmap_mode='r')


@torch.inference_mode()
def cached_features(net,manifest,ix,pixels):
    # Use exactly the existing augmentation distribution; transformation parameters shared across frames.
    from expanded_eval_formation_ssl import shifted_window
    def encode(x):
        with torch.autocast('cuda',torch.bfloat16):
            return net.encode(TF.normalize(x.cuda().contiguous(memory_format=torch.channels_last),MEAN,STD)).cpu()
    unique,inverse=np.unique(ix,return_inverse=True)
    clean=[]
    for start in tqdm(range(0,len(unique),128),desc='Fit clean',mininterval=8):
        x=torch.from_numpy(pixels[unique[start:start+128]]).permute(0,3,1,2).float()/255
        clean.append(encode(x))
    z=torch.cat(clean)[inverse.reshape(ix.shape)]
    shifted=[]
    for start in tqdm(range(0,len(ix),24),desc='Fit paired',mininterval=8):
        s=ix[start:start+24]
        x=torch.from_numpy(pixels[s]).permute(0,1,4,2,3).float()/255
        batch=torch.cat([shifted_window(v,1000000+manifest[start+j]['index']) for j,v in enumerate(x)])
        shifted.append(encode(batch).reshape(-1,6,768))
    out=torch.stack([z,torch.cat(shifted)],dim=1)
    np.save(OUT/'fit_C_paired.npy',out.numpy())
    return out.cuda()


def fit(z,manifest):
    rng=np.random.default_rng(0)
    groups=defaultdict(list)
    for i,w in enumerate(manifest):
        groups[w['group']].append(i)
    pools=list(groups.values())
    picks=np.array([[rng.choice(pools[j]) for j in rng.choice(len(pools),64,replace=False)] for _ in range(1024)])
    np.save(OUT/'schedule.npy',picks)
    picks=torch.tensor(picks,device=z.device)
    for arm in ARMS:
        torch.manual_seed(0)
        model=Readout().to(z.device)
        opt=torch.optim.Adam(model.parameters(),lr=.0005)
        def save(n):
            torch.save(dict(arm=arm,step=n,model={k:v.cpu() for k,v in model.state_dict().items()},
                            optimizer=opt.state_dict()),OUT/f'{arm}_{n:04}.pt')
        save(0)
        history=[]
        for n,ind in enumerate(tqdm(picks,desc=arm,mininterval=5),1):
            x=z[ind]
            edge=x[:,:,:5].diff(dim=2)
            length=edge.norm(dim=-1,keepdim=True)
            dirs=edge/length.clamp_min(1e-6)
            consensus=dirs.sum(1,keepdim=True)
            valid=(length.squeeze(-1)>1e-6).all(1)&(consensus[:,0].norm(dim=-1)>1e-6)
            assert valid.any()
            target=dirs if arm=='Control' else F.normalize(consensus,dim=-1)
            y=model(x)
            err=(y[:,:,:5].diff(dim=2)/length.clamp_min(1e-6)-target).square().sum(-1)
            motion=err.masked_select(valid[:,None]).mean()
            def dist(v,inter):
                c=v[:,:,2]
                d=c-(c.roll(1,0) if inter else v[:,:,5])
                return d.square().sum(-1)*.5
            def protect(inter):
                base=dist(x,inter)
                return ((dist(y,inter)-base)/base.clamp_min(1e-6)).square().mean()
            far,inter=protect(False),protect(True)
            loss=motion+far+inter
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            history.append([n,*[t.detach().item() for t in (motion,far,inter)],int(valid.sum())])
            if n in STEPS:save(n)
        write(arm+'_fit.json',history)


@torch.inference_mode()
def gallery(net):
    from expanded_eval_formation_ssl import abo_panels, pixels
    _,_,_,_,sq,ref,ends,dev,_,monitor=abo_panels()
    # Match the original unique-key batch boundaries, including its final partial batch.
    keys=list(dict.fromkeys(ref+dev+monitor))
    where={k:i for i,k in enumerate(keys)}
    reference_keys=set(ref)
    keep=np.empty((len(keys),768),dtype=np.float32)
    with ThreadPoolExecutor(8) as pool:
        for i in tqdm(range(0,len(keys),128),desc='Reference views',mininterval=12):
            ks=keys[i:i+128]
            if not any(k in reference_keys for k in ks):continue
            rgb=pixels(list(pool.map(lambda k:official_crop(k[0],k[1],sq[k[0]]),ks)))
            rgb=TF.normalize(rgb.cuda().contiguous(memory_format=torch.channels_last),MEAN,STD)
            with torch.autocast('cuda',torch.bfloat16):
                keep[i:i+len(ks)]=net.encode(rgb).cpu().numpy()
    bank=keep[[where[k] for k in ref]]
    orig=unit(np.stack([bank[i:j].mean(0) for i,j in zip([0,*ends[:-1]],ends)]))
    with np.load(EV/'C_abo.npz') as f: error=float(np.abs(orig-f['means']).max())
    assert error<1e-6,error
    np.save(OUT/'gallery_C.npy',bank)
    np.save(OUT/'gallery_ends.npy',ends)
    return error


def formation_runtime():
    external = PREV / 'implementation'
    bundled = Path(__file__).resolve().parent / 'formation_runtime'
    chosen = external if (external / 'expanded_eval_formation_ssl.py').is_file() else bundled
    if str(chosen) not in sys.path:
        sys.path.insert(0, str(chosen))


def worker():
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    formation_runtime()
    assert torch.cuda.device_count()==1
    manifest,ix,pixels=fit_inputs()
    ck=torch.load(PREV/'C.pt',weights_only=True,map_location='cpu')
    assert (ck['arm'],ck['step'],ck['seed'])==('C',15360,0)
    net=FormationEncoder().to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
    net.load_state_dict(ck['model'])
    z=cached_features(net,manifest,ix,pixels)
    # Fit-only signal check; no development embeddings used by either optimizer.
    e=z[:,:,:5].diff(dim=2)
    valid=(e.norm(dim=-1)>1e-6).all(1)
    dirs=F.normalize(e,dim=-1)
    valid&=dirs.sum(1).norm(dim=-1)>1e-6
    assert valid.float().mean()>.99 and torch.isfinite(z).all()
    write('fit_check.json',dict(windows=len(ix),groups=len({w['group'] for w in manifest}),
         families=len({w['family'] for w in manifest}),valid_fraction=valid.float().mean().item(),
         teacher_edge_agreement=(dirs[:,0]*dirs[:,1]).sum(-1)[valid].mean().item()))
    fit(z,manifest)
    del z
    write('gallery_check.json',dict(max_abs_C_mean_error=gallery(net)))


def launch():
    path=OUT/'gpu_ledger.json'
    start=time.monotonic()
    with path.open('x') as f:
        json.dump(dict(status='reserved',devices=1,limit_hours=1,started_unix=time.time()),f)
    proc=subprocess.Popen([sys.executable,__file__,'--worker'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),start_new_session=True)
    status='failed'
    try:
        code=proc.wait(timeout=max(1,3550-(time.monotonic()-start)))
        status='complete' if code==0 else 'failed'
    except subprocess.TimeoutExpired:
        status='budget_stop'
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        write('gpu_ledger.json',dict(status=status,devices=1,hours=(time.monotonic()-start)/3600,limit_hours=1,
                                      protocol_sha=sha(OUT/'protocol.json'),code_sha=sha(Path(__file__))))
    if status!='complete':raise SystemExit(status)


if __name__=='__main__':
    worker() if sys.argv[1:]==['--worker'] else launch()
