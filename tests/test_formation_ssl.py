"""Regression tests for global NT-Xent gradient scaling and the seven geometry terms."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
from formation_ssl import angle_of, contrastive, fit_reference, geometry, gradients, training_risk
from train_instance_aware import batch_terms, smoothness


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    # Single-process reference with both replicas' features before the reducer is active.
    x=torch.randn(2,2,128,5,dtype=torch.float64)
    p=torch.randn(5,9,dtype=torch.float64,requires_grad=True)
    full=F.normalize(x@p,dim=-1)
    reference=contrastive(full.flatten(1,2))
    true_grad=torch.autograd.grad(reference,p)[0]
    dist.init_process_group("gloo",init_method=rendezvous,world_size=2,rank=rank)
    try:
        local=contrastive(F.normalize(x[:,rank]@p,dim=-1))
        g,=gradients(local,[p],False)
        torch.testing.assert_close(local,reference)
        torch.testing.assert_close(g,true_grad)
    finally:
        dist.destroy_process_group()


def check_global_gather():
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_worker,args=((Path(tmp)/"rendezvous").as_uri(),),nprocs=2,join=True)


def check_risk_parity():
    torch.manual_seed(19)
    features=F.normalize(torch.randn(16*8,768),dim=-1)
    points=features[:80].reshape(16,5,-1)
    c=F.normalize(torch.randn_like(points),dim=-1)
    keys=[str(i) for i in range(16)]
    wins=[dict(id=k,weight=1/(i+1),group=i%4) for i,k in enumerate(keys)]
    weights=torch.tensor([w["weight"] for w in wins])
    ref,valid=angle_of(c[:,2]-c[:,0],c[:,4]-c[:,2])
    measured=geometry(points,weights,keys,ref,valid)
    cap=dict.fromkeys(("d5","d5_p95","excess","paired","jerk","coarse","coarse_p90"),0.)
    baseline=dict.fromkeys(("d5","d5_quantile","excess","paired","jerk","coarse","coarse_quantile"),1.)
    _,legacy=smoothness(batch_terms(features,c.numpy(),wins),wins,cap,baseline)
    np.testing.assert_allclose(measured.numpy(),[legacy[k] for k in cap],rtol=1e-5)
    locked=fit_reference(c,wins)
    actual=training_risk(points,list(range(16)),wins,locked)
    expected=((measured-locked["cap"]).relu()/locked["scale"]).mean()
    torch.testing.assert_close(actual,expected)

class FormationTests(unittest.TestCase):
    test_global_gather = staticmethod(check_global_gather)
    test_risk_parity = staticmethod(check_risk_parity)


if __name__ == "__main__":
    unittest.main()
