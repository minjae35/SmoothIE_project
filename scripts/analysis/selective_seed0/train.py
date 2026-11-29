import argparse,hashlib,json,os,time
from surface import *
from torch.utils.data import DataLoader

def loader(start,end):
    return DataLoader(Inputs(start,end),batch_size=None,num_workers=4,pin_memory=True,prefetch_factor=2)
def gpu(x):return {k:v.cuda(non_blocking=True) for k,v in x.items()}
def run(arm):
    model=Model(); initial=init_hash(model.net)
    if arm=='calibrate':
        norms=[];samples=[]
        for batch in loader(0,32):
            samples.append(digest(batch));out=objective(model,gpu(batch))
            norms.append([torch.linalg.vector_norm(torch.stack([g.norm() for g in torch.autograd.grad(v,model.params,retain_graph=True)])).item() for v in out[:3]])
        median=np.median(norms,axis=0)
        assert np.isfinite(median).all() and np.all(median>0)
        write(OUT/'calibration.json',dict(seed=0,steps=list(range(32)),norms=norms,medians=median.tolist(),
              local=float(.1*median[0]/median[1]),global_coefficient=float(.1*median[0]/median[2]),
              batch_hashes=samples,initial=initial,inputs_sha256=hashlib.sha256((MANIFEST/'quality_inputs.json').read_bytes()).hexdigest()))
        return
    config=json.loads((OUT/'calibration.json').read_text());assert initial==config['initial']
    folder=OUT/arm;folder.mkdir(exist_ok=True);opt=torch.optim.AdamW(model.params,lr=1e-5,weight_decay=1e-4)
    assert all(g['lr']==1e-5 and g['weight_decay']==1e-4 for g in opt.param_groups)
    write(folder/'effective_config.json',dict(seed=0,initial=initial,lr=opt.param_groups[0]['lr'],weight_decay=opt.param_groups[0]['weight_decay'],clip=1,rank=4,alpha=4,last_blocks=4,temperature=.1,anchor_weight=.2,anchor_radius=.2,updates=10000,
          trainable_parameters=sum(p.numel() for p in model.params),optimizer='AdamW',dtype='bf16',inputs_sha=config['inputs_sha256']))
    save=folder/'checkpoint.pt';start=0;begin=time.time();clip_count=0
    if save.exists():
        ck=torch.load(save,map_location='cpu',weights_only=False);start=ck['step'];model.net.load_lora_state(ck['model'])
        opt.load_state_dict(ck['optimizer']);begin=ck['begin'];clip_count=ck['clip_count']
    if start>=10000:return
    with (folder/'log.jsonl').open('a',buffering=1) as f:
        last=time.monotonic();wait_s=0.;stats=[];window=last
        for i,batch in enumerate(loader(start,10000),start+1):
            wait_s+=time.monotonic()-last
            if i<=32:assert digest(batch)==config['batch_hashes'][i-1]
            d=gpu(batch);opt.zero_grad(set_to_none=True)
            base,l,g,rank,anchor=objective(model,d)
            loss=base
            if arm=='local':loss=base+config['local']*l
            if arm=='global':loss=base+config['global_coefficient']*g
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True);opt.step()
            stats.append(torch.stack([loss,rank,anchor,l,g,norm]).detach())
            if i%100==0:
                arr=torch.stack(stats).cpu().numpy();assert np.isfinite(arr).all()
                clips=int((arr[:,-1]>1).sum());clip_count+=clips;stats=[]
                row=dict(step=i,now=time.time(),elapsed=time.time()-begin,window_s=time.monotonic()-window,input_wait_s=wait_s,
                         avg_loss_rank_anchor_local_global_norm=arr.mean(0).tolist(),clips=clips,cumulative_clips=clip_count)
                print(json.dumps(row),file=f);print(arm,i,round(row['elapsed'],1),flush=True)
                wait_s=0.;window=time.monotonic()
            if i%1000==0 or i==100:
                tmp=save.with_suffix('.tmp');torch.save(dict(model=model.net.lora_state(),optimizer=opt.state_dict(),step=i,begin=begin,
                  clip_count=clip_count,seed=0,arm=arm,initial=initial,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp);tmp.replace(save)
            last=time.monotonic()
    write(folder/'finished.json',dict(arm=arm,step=i,begin=begin,end=time.time(),wall_s=time.time()-begin,clips=clip_count,initial=initial))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=['calibrate','control','local','global']);run(parser.parse_args().arm)
