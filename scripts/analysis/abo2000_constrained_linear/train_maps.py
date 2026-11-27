from common import *
import torch.nn.functional as F

def unit_t(x):
    return F.normalize(x,dim=-1)

def distance(a,b):
    return 0.5*(a-b).square().sum(-1)

def local_shape(z):
    chords=z[:,1:5]-z[:,:4]
    length=chords.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    direction=chords/length
    return length.squeeze(-1).log(),(direction[:,:-1]*direction[:,1:]).sum(-1)

def run(role, data, target):
    output=OUT/f'{role}_map.npz'
    if output.exists():
        raise FileExistsError(output)
    cache=torch.as_tensor(data[role],device=DEVICE)
    anchors=torch.as_tensor(data['anchors'],device=DEVICE)
    ends=data['ends']
    starts=np.r_[0,ends[:-1]]
    frozen=data['frozen_pairs']
    frozen_d90=float((0.5*(frozen[:,0]-frozen[:,1])**2).sum(-1).mean())
    original=cache[anchors]
    history=[]
    eye=torch.eye(768,device=DEVICE)
    residual=torch.zeros_like(eye,requires_grad=True)
    bias=torch.zeros(768,device=DEVICE,requires_grad=True)
    optimizer=torch.optim.Adam([residual,bias],lr=.0003)
    def mapped(x,step=1.):
        return unit_t(x@(eye+step*residual)+step*bias)
    def pair_mean(v):
        return distance(v[:,2],v[:,5]).mean()
    raw_d90=float(pair_mean(original))
    rng=np.random.default_rng(0)
    for step in range(256):
        family=rng.choice(len(ends),64,replace=False)
        views=np.stack([rng.choice(ends[i]-starts[i],4,replace=False)+starts[i] for i in family])
        ids=torch.as_tensor(family,device=DEVICE)
        mean=unit_t(mapped(cache[views]).mean(1))
        distill=distance(mean,target[ids]).mean()
        src=original[ids]
        out=mapped(src)
        raw_log,raw_cos=local_shape(src)
        log,cos=local_shape(out)
        loss=distill+(log-raw_log).square().mean()+(cos-raw_cos).square().mean()+(pair_mean(out)/pair_mean(src)-1).square()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite loss')
        history.append([float(loss.detach()),float(distill.detach())])
    with torch.no_grad():
        trials=[]
        for fraction in [2.**(-i) for i in range(11)]+[0.]:
            d90=float(pair_mean(mapped(original,fraction)))
            feasible=.9<=d90/frozen_d90<=1.1 and .98<=d90/raw_d90<=1.02
            trials.append({'fraction':fraction,'ratio_frozen':d90/frozen_d90,'ratio_raw':d90/raw_d90,'feasible':feasible})
            if feasible:break
        with output.open('xb') as fp:
            np.savez(fp,W=(eye+fraction*residual).cpu().numpy(),b=(fraction*bias).cpu().numpy())
    return {'raw_d90_ratio':raw_d90/frozen_d90,'final':trials[-1],'fit_projection':trials,'history':history}

def main():
    assert sha256(OUT/'protocol.txt')=='b002dbbe85269d6e80b8869648e3928a8019e3ba4e0ed895115dfdf20e1dc4ac'
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    data=np.load(OUT/'fit.npz')
    old=np.load(OLD/'features.npz')
    assert np.array_equal(data['families'],old['fit_ids'])
    target=torch.as_tensor(old['control_fit'],device=DEVICE)
    fit={role:run(role,data,target) for role in ROLES}
    write(OUT/'fit_report.json',fit)
    print({k:v['final'] for k,v in fit.items()})
if __name__=='__main__':main()
