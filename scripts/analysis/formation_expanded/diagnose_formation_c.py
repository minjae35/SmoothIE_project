"""Frozen-checkpoint, paired 2-resolution x 3-readout diagnostic on the existing semantic panel."""
import json
from pathlib import Path
import time
import hashlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from formation_baseline import interval
from formation_batches import MEAN, STD
from formation_ssl import FormationEncoder
from formation_abo_lock import OUT, read, require, sha
from smoothie.data.transforms import pad_to_square

TARGET=OUT/"c_diagnostic"
SIZES=(128,224)
TAPS=("pool512","z768","q128")


class MatchedPanel(Dataset):
    def __init__(self, rows):
        self.rows=rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        with Image.open(self.rows[i][0]) as image:
            padded=pad_to_square(image.convert("RGB"))
            return tuple(TF.normalize(TF.to_tensor(TF.resize(padded,[size,size],InterpolationMode.BICUBIC,antialias=True)),MEAN,STD) for size in SIZES)


def hits(features, ref_labels, query_labels):
    units=torch.cat(features)
    reference, query=units.split([len(ref_labels),len(query_labels)])
    out=[]
    for i,chunk in enumerate(query.split(256)):
        scores=(chunk@reference.T).cpu().numpy()
        tied=scores==scores.max(1,keepdims=True)
        correct=ref_labels==query_labels[i*256:i*256+len(chunk),None]
        out.extend((tied*correct).sum(1)/tied.sum(1))
    out=np.array(out)
    return np.array([out[query_labels==c].mean() for c in sorted(set(query_labels))])


@torch.inference_mode()
def run():
    panel=read(OUT/"imagenet_semantic.json")
    locked=read(OUT/"data_lock.json")
    require(sha(OUT/"imagenet_semantic.json")==locked["files"]["imagenet_semantic.json"],"Changed panel")
    labels=[np.array([r[1] for r in panel[k]]) for k in ("reference","query")]
    require(all(len(np.unique(y))==1000 and np.all(np.unique(y,return_counts=True)[1]==5) for y in labels),"Unbalanced panel")
    models={}
    pooled={}
    features={}
    inputs={}
    for arm,step in (("initial",0),("C",6144)):
        p=OUT/f"{arm}.pt"
        ck=torch.load(p,map_location="cpu",weights_only=True)
        require(ck["step"]==step and ck["arm"]=="C","Wrong endpoint")
        model=FormationEncoder()
        model.load_state_dict(ck["model"],strict=True)
        models[arm]=model.eval().cuda().to(memory_format=torch.channels_last)
        models[arm].encoder.avgpool.register_forward_hook(lambda module,inp,out,arm=arm:pooled.update({arm:out.flatten(1)}))
        inputs[arm]=sha(p)
    keys=[(arm,s,t) for arm in models for s in SIZES for t in TAPS]
    features={key:[] for key in keys}
    for role in ("reference","query"):
        loader=DataLoader(MatchedPanel(panel[role]),batch_size=128,num_workers=8,pin_memory=True)
        for batch in loader:
            for size,x in zip(SIZES,batch):
                x=x.cuda(non_blocking=True)
                for arm,net in models.items():
                    with torch.autocast("cuda",torch.bfloat16):
                        z=net.encode(x)
                        q=F.normalize(net.projector(z).float(),dim=-1)
                        h=F.normalize(pooled[arm].float(),dim=-1)
                    for name,unit in zip(TAPS,(h,z,q)):
                        features[arm,size,name].append(unit)
    per_class={f"{arm}_{s}_{t}":hits(features[arm,s,t],*labels) for arm,s,t in keys}
    for arm,step in (("initial",0),("C",6144)):
        expected=np.load(OUT/f"C_semantic_{step:04d}.npy")
        require(np.array_equal(per_class[f"{arm}_224_z768"],expected),"224 z768 historical class result differs")
    np.savez(TARGET/"per_class.npz",**per_class)
    base=per_class["C_224_z768"]
    def delta(x):
        return dict(point=float(x.mean()),ci95=interval(x))
    records={}
    for size in SIZES:
        for t in TAPS:
            tag=f"{size}_{t}"
            val=per_class["C_"+tag]
            records[tag]=dict(initial=float(per_class["initial_"+tag].mean()),C=float(val.mean()),
                              C_minus_initial=delta(val-per_class["initial_"+tag]),
                              C_minus_registered=delta(val-base),
                              same_tap_128_minus_224=delta(per_class["C_128_"+t]-per_class["C_224_"+t]))
    (TARGET/"results.json").write_text(json.dumps(dict(checkpoints_sha256=inputs,panel_sha256=locked["files"]["imagenet_semantic.json"],
               frozen=True,steps_trained=0,exact_224_z768_class_reproduction=True,rows=records),indent=2)+"\n")


if __name__=="__main__":
    TARGET.mkdir(exist_ok=True)
    ledger=TARGET/"gpu_ledger.json"
    prior=read(OUT/"run_status.json")["gpu_job_allocation_hours"]
    with ledger.open("x") as f:json.dump(dict(status="running",prior=prior,devices=1),f)
    start=time.monotonic()
    status="failed"
    try:
        run()
        status="complete"
    finally:
        used=(time.monotonic()-start)/3600
        ledger.write_text(json.dumps(dict(status=status,devices=1,gpu_hours=used,prior=prior,cumulative=prior+used),indent=2)+"\n")
