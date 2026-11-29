"""SmoothIE Formation v3 model and one update. Buffers and parameters are FP32."""
from contextlib import nullcontext
from math import cos, pi
import os

import torch
from torch import nn
from torch.nn import functional as F
from torch import distributed as dist
from torch.distributed.nn.functional import all_gather
from torchvision.models import resnet18

from train_instance_aware import angle_of, weighted_mean
from expanded_formation_progress import progress

METRICS = ("d5", "d5_p95", "excess", "paired", "jerk", "coarse", "coarse_p90")


class FormationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Linear(512, 768)
        self.projector = nn.Sequential(nn.Linear(768, 2048), nn.BatchNorm1d(2048),
                                       nn.ReLU(), nn.Linear(2048, 128))

    def encode(self, images):
        return F.normalize(self.encoder(images).float(), dim=-1)

    def forward(self, images, originals, windows):
        # Local layout: photo view 0, photo view 1, window observation 0, observation 1.
        z = self.encode(images)
        photo = z[:2*originals].reshape(2, originals, -1)
        motion = z[2*originals:].reshape(2, windows, 5, -1)
        centers = torch.cat((photo, motion[:, :, 2]), dim=1)
        q = F.normalize(self.projector(centers.flatten(0, 1)).float(), dim=-1)
        return q.reshape(2, originals+windows, -1), motion


def gather(t):
    return torch.cat(all_gather(t.contiguous())) if dist.is_initialized() else t


def contrastive(q):
    q = torch.cat([gather(view) for view in q])
    n = len(q)
    logits = q @ q.T / .1
    mask = torch.eye(n, device=q.device, dtype=torch.bool)
    positives = (torch.arange(n, device=q.device) + n//2) % n
    return F.cross_entropy(logits.masked_fill(mask, -torch.inf), positives)


def quantile(values, weights, ids, level):
    # Tie ordering is the existing weighted scorer's lexical window/edge order.
    keys = sorted(range(len(ids)), key=ids.__getitem__)
    indices = torch.tensor(keys, device=values.device)
    order = indices[torch.argsort(values.detach()[indices], stable=True)]
    cumulative = weights[order].double().cumsum(0)
    return values[order[torch.searchsorted(cumulative, level*cumulative[-1])]]


def geometry(z, weights, ids, reference_angle, reference_valid, fast=False):
    fine, ok = angle_of(z[:,2]-z[:,1], z[:,3]-z[:,2])
    coarse, coarse_ok = angle_of(z[:,2]-z[:,0], z[:,4]-z[:,2])
    delta = z[:,1:]-z[:,:-1]
    length = delta.norm(dim=-1)
    logs = length.clamp_min(1e-12).log()
    edges = (1-(z[:,1:]*z[:,:-1]).sum(-1)).flatten()
    edge_w = weights.repeat_interleave(4)/4
    edge_ids = [f"{k}|d5|{i}" for k in ids for i in range(4)]
    valid = ok & coarse_ok
    pair = ok & reference_valid
    speed = (length >= 1e-6).all(dim=1)
    # The common all-valid batch has no masked-out rows. Preserve reduction order.
    if fast and (valid & pair & speed).all().item():
        return torch.stack((weighted_mean(edges, edge_w), quantile(edges,edge_w,edge_ids,.95),
                            weighted_mean(F.relu(fine-.5*coarse),weights),
                            weighted_mean(F.relu(fine-.5*reference_angle),weights),
                            weighted_mean(logs.diff(n=2).abs().mean(1),weights),
                            weighted_mean(coarse,weights), quantile(coarse,weights,ids,.9)))
    if not all(mask.any() for mask in (valid,pair,speed,coarse_ok)):
        raise ValueError("Undefined A+B metric")
    coarse_ids = [k for k, keep in zip(ids, coarse_ok.tolist()) if keep]
    return torch.stack((weighted_mean(edges, edge_w), quantile(edges,edge_w,edge_ids,.95),
                        weighted_mean(F.relu(fine[valid]-.5*coarse[valid]),weights[valid]),
                        weighted_mean(F.relu(fine[pair]-.5*reference_angle[pair]),weights[pair]),
                        weighted_mean(logs.diff(n=2).abs().mean(1)[speed],weights[speed]),
                        weighted_mean(coarse[coarse_ok],weights[coarse_ok]),
                        quantile(coarse[coarse_ok],weights[coarse_ok],coarse_ids,.9)))


@torch.no_grad()
def fit_reference(points, windows):
    """C endpoint on all clean locked fit windows in manifest order, one use before M/S."""
    if len(points) != len(windows) or points.shape[1:] != (5,768):
        raise ValueError("Wrong C fit reference shape")
    ids = [w["id"] for w in windows]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated fit window ID")
    weights = points.new_tensor([w["weight"] for w in windows])
    ref, valid = angle_of(points[:,2]-points[:,0],points[:,4]-points[:,2])
    baseline = geometry(points,weights,ids,ref,valid)
    components = {}
    for i,w in enumerate(windows):
        components.setdefault(w["group"],[]).append(i)
    component_metrics = []
    for indices in components.values():
        component_metrics.append(geometry(points[indices],weights[indices],[ids[i] for i in indices],
                                          ref[indices],valid[indices]))
    median = torch.quantile(torch.stack(component_metrics).abs(),.5,dim=0)
    scale = torch.maximum(baseline.abs(),median).clamp_min(1e-6)
    cap = baseline.clone()
    cap[:5] -= .05*baseline[:5].abs()
    return dict(b=baseline,cap=cap,scale=scale,reference_angle=ref,reference_valid=valid,ids=ids)


def training_risk(z, indices, windows, reference, fast=False):
    ids = [windows[i]["id"] for i in indices]
    if ids != [reference["ids"][i] for i in indices]:
        raise ValueError("Fixed E reference mismatch")
    weights = z.new_tensor([windows[i]["weight"] for i in indices])
    value = geometry(z,weights,ids,reference["reference_angle"][indices].to(z),
                     reference["reference_valid"][indices].to(z.device),fast)
    return ((value-reference["cap"].to(z)).relu()/reference["scale"].to(z)).mean()


def learning_rate(step):
    warm = int(os.environ["FORMATION_WARMUP_STEPS"])
    if not 1 <= step <= 15360:
        raise ValueError("step outside locked schedule")
    if step <= warm:
        return 1.20 * step/warm
    return .60*(1+cos(pi*(step-warm)/(15360-warm)))


def gradients(loss, params, retain):
    grads = list(torch.autograd.grad(loss, params, retain_graph=retain))
    if dist.is_initialized():
        # autograd.grad bypasses DDP reducer hooks. Explicitly mean-reduce once.
        flat = torch.cat([g.contiguous().view(-1) for g in grads])
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
        grads = [v.view_as(p) for v,p in zip(flat.split([p.numel() for p in params]),params)]
    return grads


@torch.no_grad()
def velocity(params, grads, buffers):
    result = []
    for p,g,b in zip(params,grads,buffers,strict=True):
        if p.ndim > 1:  # bias and normalization scale skip decay and adaptation
            g = g.add(p,alpha=1e-4)
            pn, gn = p.norm(), g.norm()
            g = g * torch.where((pn > 0) & (gn > 0), .001*pn/gn.clamp_min(1e-30), 1.)
        result.append(g.add(b,alpha=.9) if b is not None else g)
    return result


def dot(a,b):
    return torch.stack([(x.double()*y.double()).sum() for x,y in zip(a,b,strict=True)]).sum()


@torch.no_grad()
def match(base, average, worst, lr):
    um = [m-c for m,c in zip(average,base)]
    uw = [w-c for w,c in zip(worst,base)]
    nm, nw = dot(um,um).sqrt(), dot(uw,uw).sqrt()
    result, mode = base, "zero_mean"
    if nm > 1e-12:
        if nw <= 1e-12:
            result, mode = average, "mean_fallback"
        else:
            result = (average if worst is average else
                      [c+(nm/nw).float()*w for c,w in zip(base,uw)])
            mode = "matched"
    delta = [v-c for v,c in zip(result,base)]
    step_s, step_m = lr*dot(delta,delta).sqrt(), lr*nm
    if not torch.isclose(step_s,step_m,rtol=1e-4,atol=1e-9):
        raise ArithmeticError("Matched additional LARS displacement outside tolerance")
    stats = dict(mode=mode, mean_step=float(step_m), actual_step=float(step_s),
                 raw_ratio=float(nw/nm) if nm > 1e-12 else None,
                 cosine=float(dot(um,uw)/(nm*nw)) if min(nm,nw) > 1e-12 else None)
    return result, stats


def update(model, arm, images, originals, windows, buffers, step, risk=None, fast=False):
    """risk(global_window_z) returns a scalar. All ranks use identical, rank-ordered metadata."""
    if arm not in ("C","M","S"):
        raise ValueError(arm)
    net = getattr(model, "module", model)
    params = list(net.encoder.parameters()) + list(net.projector.parameters())
    count = len(list(net.encoder.parameters()))
    if len(buffers) != len(params):
        raise ValueError("momentum state does not match model")
    lr = learning_rate(step)
    context = model.no_sync() if hasattr(model,"no_sync") else nullcontext()
    with context:
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            q, motion = model(images,originals,windows)
        ssl = contrastive(q)
        g_ssl = gradients(ssl,params,retain=arm!="C")
        if fast and arm == "M":
            vel = [None]*count + velocity(params[count:],g_ssl[count:],buffers[count:])
        else:
            vel = velocity(params,g_ssl,buffers)
        log = dict(ssl=float(ssl.detach()),lr=lr)
        if arm != "C":
            r0,r1 = (risk(gather(view)) for view in motion)
            mean = (r0+r1)/2
            vals = torch.stack((r0.detach(),r1.detach())).tolist() if fast else (r0.item(),r1.item())
            which = 0 if vals[0]>vals[1] else (1 if vals[1]>vals[0] else -1)
            distinct = arm=="S" and which != -1
            def extra_velocity(loss, retain):
                g = gradients(loss,params[:count],retain)
                return velocity(params[:count],[a+b for a,b in zip(g_ssl,g)],buffers[:count])
            avg = extra_velocity(mean,distinct)
            if arm=="S":
                worst = extra_velocity((r0,r1)[which],False) if distinct else avg
                avg,stats = match(vel[:count],avg,worst,lr)
                log.update(stats)
            vel[:count] = avg
            log.update(r0=vals[0],r1=vals[1],selection=which)
    with torch.no_grad():
        if not torch.stack([v.isfinite().all() for v in vel]).all().item():
            raise FloatingPointError("Nonfinite update")
        if arm=="C" and (step==1 or step%128==0 or step==int(os.environ["FORMATION_WARMUP_STEPS"])):
            pn=dot(params,params).sqrt()
            log["parameter_norm"]=float(pn)
            log["relative_update_norm"]=float(lr*dot(vel,vel).sqrt()/pn)
        for p,v in zip(params,vel):
            p.add_(v,alpha=-lr)
    buffers[:] = vel
    if os.environ.get("SMOOTHIE_FORMATION_PHASE") == "train":
        progress("Train",arm,step,15360,log)
    return log
