from copy import deepcopy
from time import monotonic
from pilot import *
from train_instance_aware import batch_terms,smoothness,preservation_loss,weighted_mean

def main():
    start=monotonic()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    sched,keys,_,ends=layout()
    index={k:i for i,k in enumerate(keys)}
    with np.load(OUT/'fit_features.npz') as f:
        assert list(zip(f['spins'].tolist(),f['az'].tolist()))==keys
        frozen=torch.from_numpy(f['frozen']).to(device)
        teacher=f['teacher']
        lookup={int(j):i for i,j in enumerate(f['teacher_indices'])}
    caps=read(AN/'instance_aware/reference_caps.json')
    init=Rotations().to(device)
    assert torch.equal(init(frozen[:128]),frozen[:128])
    info={}
    for role in ['control','candidate']:
        model=deepcopy(init)
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        history=[]
        for windows,bundle in zip(sched['batches'],sched['preserve']):
            def idx(w,a): return index[w['spin_id'],a]
            slots=[idx(w,a) for w in windows for a in w['slots']]
            far=[idx(w,w['far']) for w in windows]
            var=[idx(w,a) for w in windows for a in w['variance']]
            group=[index[item['spin_id'],item['azimuth']] for item in bundle]
            points=teacher[[lookup[i] for i in slots]].reshape(16,5,768)
            refvar=torch.tensor(teacher[[lookup[i] for i in var]],device=device).reshape(16,2,768)
            x=frozen[slots+far+var+group]
            y=model(x)
            terms=batch_terms(y[:128],points,windows)
            weights=x.new_tensor([w['weight'] for w in windows])
            d90=weighted_mean(1-(x[:80].reshape(16,5,768)[:,2]*x[80:96]).sum(-1),weights)
            prop_within=weighted_mean(.5*(refvar[:,0]-refvar[:,1]).square().sum(-1),weights)
            _,hinge,_=preservation_loss(y[128:],x[128:],None,weighted_mean(terms['d90'],weights),
                weighted_mean(terms['within'],weights),d90,prop_within)
            fidelity=(y[128:]-x[128:]).square().sum(-1).mean()
            ab,parts=smoothness(terms,windows,caps['caps'],caps['proposed'])
            loss=hinge+fidelity+(ab if role=='candidate' else 0.)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if not torch.isfinite(loss):raise ValueError('nonfinite train loss')
            opt.step()
            history.append(dict(step=len(history)+1,loss=loss.item(),hinge=hinge.item(),fidelity=fidelity.item(),ab=ab.item(),preclip_norm=norm.item()))
        assert len(history)==250 and all(torch.isfinite(p).all() for p in model.parameters())
        with (OUT/f'{role}.pt').open('xb') as f: torch.save(model.cpu().state_dict(),f)
        info[role]=history
    save('training.json',{'history':info,'steps_per_arm':250,'parameters_per_arm':sum(p.numel() for p in init.parameters()),'seconds':monotonic()-start})
if __name__=='__main__':main()
