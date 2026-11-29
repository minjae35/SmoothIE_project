"""Fixed monitor panels and semantic 1-NN for the Formation C quality gate."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import functional as TF

from expanded_formation_abo_lock import OUT,read
from expanded_formation_batches import photo_views,MEAN,STD
from smoothie.data.transforms import geometry,POLICY_PAD_SQUARE


class Panel(Dataset):
    def __init__(self, paths, augmented):
        self.paths=paths
        self.augmented=augmented

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,i):
        if self.augmented:
            return photo_views(self.paths[i],2**28+i)
        with Image.open(self.paths[i]) as im:
            return TF.normalize(TF.to_tensor(geometry(im.convert("RGB"),POLICY_PAD_SQUARE)),MEAN,STD)


@torch.inference_mode()
def monitor(net, limit=None):
    paths=read(OUT/"imagenet_monitor.json")
    if limit:paths=paths[:limit]
    loader=DataLoader(Panel(paths,True),batch_size=256,num_workers=6,pin_memory=True)
    loss,top,emb=[],[],[]
    net.eval()
    for batch in loader:
        rgb=batch.transpose(0,1).flatten(0,1).cuda(non_blocking=True)
        with torch.autocast("cuda",torch.bfloat16):
            z=net.encode(rgb)
            q=F.normalize(net.projector(z).float(),dim=-1)
        logits=q@q.T/.1
        logits.fill_diagonal_(-torch.inf)
        n=len(q)//2
        positive=(torch.arange(len(q),device=q.device)+n)%len(q)
        loss.append(F.cross_entropy(logits,positive,reduction="none").view(2,n).mean(0).cpu().numpy())
        tied=logits==logits.amax(1,keepdim=True)
        score=tied[torch.arange(len(q)),positive]/tied.sum(1)
        top.append(score.view(2,n).mean(0).cpu().numpy())
        emb.append(z.cpu().numpy())
    features=np.concatenate(emb).astype(np.float64)
    centered=features-features.mean(0)
    eig=np.maximum(0,np.linalg.eigvalsh(centered.T@centered/(len(centered)-1)))
    eig=eig[eig>max(1e-12,1e-8*eig[-1])]
    prob=eig/eig.sum()
    return dict(loss=np.concatenate(loss),top1=np.concatenate(top),rank=np.exp(-(prob*np.log(prob)).sum())/features.shape[1],
                variance=centered.var(0,ddof=1).mean())


@torch.inference_mode()
def semantic(net,per_class=None):
    groups=read(OUT/"imagenet_semantic.json")
    net.eval()
    def features(role):
        pairs=groups[role]
        if per_class:
            cats=sorted({r[1] for r in pairs})[:per_class]
            pairs=[r for r in pairs if r[1] in cats]
        loader=DataLoader(Panel([r[0] for r in pairs],False),batch_size=128,num_workers=6,pin_memory=True)
        encoded=[]
        for rgb in loader:
            with torch.autocast("cuda",torch.bfloat16):
                encoded.append(net.encode(rgb.cuda(non_blocking=True)))
        return torch.cat(encoded),np.array([r[1] for r in pairs])
    ref,rl=features("reference");query,ql=features("query")
    outcome=[]
    for i,chunk in enumerate(query.split(256)):
        sims=(chunk@ref.T).cpu().numpy()
        tied=sims==sims.max(1,keepdims=True)
        outcome.extend(((tied*(ql[256*i:256*i+len(chunk),None]==rl)).sum(1)/tied.sum(1)).tolist())
    hits=np.array(outcome)
    return np.array([hits[ql==c].mean() for c in sorted(set(ql))])


def interval(delta):
    delta=np.asarray(delta,dtype=float)
    rng=np.random.default_rng(0)
    means=np.concatenate([delta[rng.integers(len(delta),size=(100,len(delta)))].mean(1) for _ in range(100)])
    return np.quantile(means,[.025,.975]).tolist()


def quality(history,initial_sem,final_sem):
    first,last=history[0],history[15360]
    loss_ci=interval(last["loss"]-first["loss"])
    pos_ci=interval(last["top1"]-first["top1"])
    sem_ci=interval(final_sem-initial_sem)
    adjacent=[]
    for a,b in ((14336,14848),(14848,15360)):
        la,lb=history[a]["loss"].mean(),history[b]["loss"].mean()
        adjacent.append(dict(loss_relative=float(abs(lb-la)/la),
                             top1_absolute=float(abs(history[b]["top1"].mean()-history[a]["top1"].mean()))))
    numeric=all(np.isfinite(np.asarray(v)).all() for stats in history.values() for v in stats.values())
    numeric=bool(numeric and all(s["variance"]>1e-8 for s in history.values()))
    gates=dict(valid=numeric,paired=loss_ci[1]<0 and pos_ci[0]>0,
               plateau=all(r["loss_relative"]<=.01 and r["top1_absolute"]<=.01 for r in adjacent),
               semantic=float(final_sem.mean())>=.05 and sem_ci[0]>.02)
    return dict(passed=all(gates.values()),gates=gates,loss_change_ci=loss_ci,positive_change_ci=pos_ci,
                last_intervals=adjacent,semantic_final=float(final_sem.mean()),semantic_gain_ci=sem_ci)
