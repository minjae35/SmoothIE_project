"""V3 end-to-end ancillary timing on permitted RGB. No sampled task scores are saved."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from PIL import Image
from torchvision.transforms import functional as TF

from expanded_formation_abo_lock import OUT,MAIN,read
from expanded_formation_batches import photo_views,MEAN,STD
from expanded_formation_ssl import FormationEncoder
from smoothie.data.transforms import geometry,POLICY_PAD_SQUARE
from analyze_core50_trajectory import load_frame
from expanded_formation_retrieval import object_results
from eval_instance_aware_hmdb51 import grab, VIDEO_ROOT
from eval_smooth_representation_main import family_flags,unit
from pilot_whole_partial import official_crop
from readout_data import list_sequences


@torch.inference_mode()
def calibrate(device):
    net=FormationEncoder().to(device).eval()
    photos=read(OUT/"imagenet_fit.json")
    rows=read(MAIN/"data/manifest.json")["rows"]
    spin=[r for r in rows if r["source"]=="spin" and r["role"]=="fit"]
    core=list_sequences()
    assert len({r['object_id'] for r in core})==15
    gallery_count=sum(len(r['paths']) for r in core if r['session']==2)
    core_count=sum(len(r['paths']) for r in core)
    hm=read(MAIN.parents[1]/"instance_aware/hmdb51_lock.json")
    lock=read(MAIN/"dev_readout_lock.json")
    times={}
    def probe(name,work,total,devices=2):
        torch.cuda.synchronize(device)
        start=time.monotonic()
        count=work()
        torch.cuda.synchronize(device)
        elapsed=time.monotonic()-start
        times[name]=dict(seconds=elapsed,measured_units=count,remaining_units=total,
                         conservative_gpu_hours=elapsed/count*total*devices/3600)
    def encode(x):
        with torch.autocast('cuda',torch.bfloat16):
            return net.encode(x.to(device))
    def rgb(arr):
        x=torch.from_numpy(np.stack(arr)).permute(0,3,1,2).float()/255.
        return TF.normalize(x,MEAN,STD)
    def view(path):
        with Image.open(path) as im:return np.asarray(geometry(im.convert('RGB'),POLICY_PAD_SQUARE))
    # No concurrent augmentation calls: photo_views uses the process CPU RNG. Loader
    # workers in production each have their own seed. Measure real transforms separately.
    with ThreadPoolExecutor(8) as pool:
        def monitor_batch():
            from expanded_formation_baseline import Panel
            from torch.utils.data import DataLoader
            loader=DataLoader(Panel(photos[:512],True),batch_size=256,num_workers=4)
            for x in loader:
                z=encode(x.transpose(0,1).flatten(0,1))
                with torch.autocast('cuda',torch.bfloat16):
                    q=torch.nn.functional.normalize(net.projector(z).float(),dim=-1)
                logits=q@q.T/.1;logits.fill_diagonal_(-torch.inf)
                targets=(torch.arange(512,device=device)+256)%512
                torch.nn.functional.cross_entropy(logits,targets)
                logits.argmax(1)
                # production computes moments from all saved z. Use the smaller covariance.
                _=z.T@z
            return 512
        probe("C_monitor_128",monitor_batch,13*4096)
        def semantics():
            z=encode(rgb(list(pool.map(view,photos[:128]))))
            (z[:64]@z[64:].T).argmax(1)
            return len(z)
        probe("semantic_224",semantics,2*10000)
        def abo():
            sample=spin[::max(1,len(spin)//128)][:128]
            a=list(pool.map(lambda r:official_crop(r["spin"],r["az"],r["square"]),sample))
            z=encode(rgb(a)).cpu().numpy()
            # Both frozen readouts on exactly four views. Only time is retained.
            family_flags(np.arange(8),np.arange(8),unit(z[:32].reshape(8,4,768).mean(1)),z[32:64].reshape(8,4,768))
            return len(z)
        # Unique reference-bank images + clean/lighting dev + monitor, and one C fit anchor.
        # Allow three observations of ABO dev (original, paired training transform, lighting).
        probe("ABO_224",abo,3*(68602+3*64*72)+2*1795)
        # C fit reference is taken at the actual training resolution and uses the same
        # deterministic crop. Encoding the larger raw 224 view gives a conservative allowance.
        probe("C_fit_reference",abo,len({i for w in read(OUT/"abo_fit_windows.json") for i in w["slots"]}))
        def core_sample():
            rr=[]
            for seq in core:
                for p in seq["paths"][:2]:
                    rr.append(dict(frame=str(p),path=p,category=seq["category"],object_id=seq["object_id"],session=seq["session"]))
            x=rgb(list(pool.map(load_frame,[r["path"] for r in rr])))
            z=encode(x).cpu().numpy()
            object_results(rr,z,z)
            return len(rr)
        probe("retrieval_224",core_sample,3*(2*core_count-gallery_count))
        def video_sample():
            import cv2
            cv2.setNumThreads(1)
            cats=sorted({r['class'] for r in hm['fit']})[:4]
            rr=[r for c in cats for r in [next(x for x in hm[k] if x['class']==c) for k in ('fit','eval')]]
            clips=list(pool.map(grab,[str(VIDEO_ROOT/r["class"]/r["filename"]) for r in rr]))
            z=encode(rgb(np.concatenate([clip for _,clip,_ in clips]))).cpu().numpy().reshape(-1,8,768)
            x=np.concatenate((z[:,:4].mean(1),z[:,4:].mean(1)),axis=1)
            LogisticRegression(C=1.,solver="lbfgs",max_iter=1000,tol=1e-4,random_state=0).fit(x[::2],cats).predict(x[1::2])
            return len(z)*8
        probe("video_224",video_sample,3*8*(len(hm["fit"])+len(hm["eval"])))
    return times


def forecast(timed,spent,remaining=None):
    remaining=remaining or dict.fromkeys(("C","M","S"),15360)
    seconds={a:max(r[a]["p90_seconds"] for r in timed) for a in remaining}
    train=sum(seconds[a]*n for a,n in remaining.items())*2/3600
    overhead=sum(v["conservative_gpu_hours"] for v in read(OUT/"ancillary_timing.json").values())
    reserve=max(2.,overhead)
    total=spent+train+reserve
    return dict(spent_gpu_hours=spent,p90_seconds=seconds,training_gpu_hours=train,
                raw_remaining_ancillary=overhead,reserved_ancillary_gpu_hours=reserve,total_gpu_hours=total,
                decision="HOLD_COMPUTE" if total>12 else ("WITHIN_TARGET" if total<=8 else "WITHIN_HARD_CAP"))
