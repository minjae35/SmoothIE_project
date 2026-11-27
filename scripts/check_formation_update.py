"""CPU implementation checks, using shortened batches. No benchmark or checkpoint output."""
import copy
import json

import numpy as np
import torch

from formation_abo_lock import MAIN, OUT, read
from formation_batches import spin_views
from formation_ssl import FormationEncoder, angle_of, geometry, match, update


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    rows = read(MAIN/"data/manifest.json")["rows"]
    windows = read(OUT/"abo_fit_windows.json")
    idx = np.load(OUT/"schedule.npz")["window"][0,:3]
    chosen = [windows[i] for i in idx]
    observations = torch.stack([spin_views(rows,w,i) for i,w in enumerate(chosen)],1)
    # Only for the math fixture: two ABO images occupy the photo slots on CPU.
    photos = observations[:,:2,2].flatten(0,1)
    ordered = torch.cat([photos,observations.flatten(0,2)])
    equal = torch.cat([photos,observations[:1].expand_as(observations).flatten(0,2)])
    model = FormationEncoder()
    reference = copy.deepcopy(model).eval()
    with torch.no_grad():
        pts = reference.encode(observations[0].flatten(0,1)).reshape(3,5,-1)
        ref,valid = angle_of(pts[:,2]-pts[:,0],pts[:,4]-pts[:,2])
    weights = torch.tensor([w["weight"] for w in chosen])
    keys = [w["id"] for w in chosen]
    def metrics(z):
        return geometry(z,weights,keys,ref,valid)
    with torch.no_grad():
        scale = metrics(pts).abs().clamp_min(1e-6)
    def risk(z):
        return (metrics(z)/scale).relu().mean()

    def step(arm, images, reversed_risks=False):
        net = copy.deepcopy(model)
        # Ask the same graph for the two risks in reversed order, preserving BN input.
        if reversed_risks:
            images = torch.cat([images[:4],images[4:].reshape(2,15,3,128,128).flip(0).flatten(0,1)])
        buffers = [None]*len(list(net.parameters()))
        log = update(net,arm,images,2,3,buffers,256,risk)
        return net,buffers,log
    def diffs(a,b):
        return max(float((x.detach()-y.detach()).abs().max()) for x,y in zip(a,b,strict=True))

    with torch.no_grad():
        z = pts.clone()
    probe = z.requires_grad_()
    probe_risk = risk(probe)
    gradient_norm = float(torch.autograd.grad(probe_risk,probe)[0].norm())
    assert gradient_norm > 0 and np.isfinite(gradient_norm)
    m,mb,_ = step("M",equal)
    s,sb,equal_log = step("S",equal)
    tied = dict(parameters=diffs(m.parameters(),s.parameters()),momentum=diffs(mb,sb),
                bn=diffs(m.buffers(),s.buffers()))
    assert equal_log["selection"] == -1 and max(tied.values()) < 1e-7
    del m,mb,s,sb
    s,sb,log = step("S",ordered)
    swapped,b2,log2 = step("S",ordered,True)
    assert log["mode"] == "matched" and log["mean_step"]>0
    assert log["selection"] == 1-log2["selection"]
    swapped_error = dict(parameters=diffs(s.parameters(),swapped.parameters()),momentum=diffs(sb,b2),
                         bn=diffs(s.buffers(),swapped.buffers()))
    for x,y in zip(sb,b2,strict=True):
        torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)
    assert swapped_error["bn"] < 1e-5 and swapped_error["parameters"] < 1e-5
    c,_,clog = step("C",ordered)
    assert np.isfinite(clog["ssl"])
    t=torch.tensor([1.,3.])
    for mean,worst,mode in ((t,t+1,"zero_mean"),(t+1,t,"mean_fallback")):
        _,stats=match([t],[mean],[worst],.3)
        assert stats["mode"]==mode
    report = dict(scope="CPU implementation fixture; 3 fit-only ABO windows, two photo slots filled with ABO, no GPU allocation; disposable state",
                  geometry_gradient_norm=gradient_norm,identical_observation_max_abs=tied,
                  exchanged_observation_max_abs=swapped_error,s=log,s_exchanged=log2,c_ssl=clog["ssl"])
    (OUT/"cpu_checks.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
