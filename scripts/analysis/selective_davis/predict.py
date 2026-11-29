"""First-frame-only DINO mask propagation; share immutable prefix across endpoints."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy,sys,time,statistics
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from davis_run import DATA,ROOT,OUT,read,sha,write
sys.path.insert(0,str(ROOT/'scripts/analysis/selective_seed0'))
from surface import Model,normalize_uint8

def models(cfg):
    base=Model()
    tails={}
    for key,path in cfg['paths'].items():
        if key!='frozen':
            arm,seed=key.split('_')
            ck=torch.load(path,map_location='cpu',weights_only=False)
            assert (ck['arm'],ck['seed'],ck['step'])==(arm,int(seed),10000)
            base.net.load_lora_state(ck['model'])
        else:assert not tails
        tails[key]=copy.deepcopy(base.bb.blocks[8:])
    return base.bb,tails

def feature_batch(rgb,bb,tails):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        x=bb.prepare_tokens_with_masks(normalize_uint8(rgb.permute(0,3,1,2),'cuda'))
        for block in bb.blocks[:8]:x=block(x)
    for k,tail in tails.items():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=x
            for block in tail:z=block(z)
            patch=bb.norm(z)[:,1:].float()
        yield k,F.normalize(patch,dim=-1)

def allowed_tiles(h,w):
    # Restrict each query stripe to source grid rows in reach of radius 12.
    index=torch.arange(h*w,device='cuda')
    y,x=index//w,index%w
    tiles=[]
    for row in range(0,h,6):
        a=row*w;b=min(h,row+6)*w
        lo=max(0,row-12)*w;hi=min(h,row+6+12)*w
        allowed=((y[a:b,None]-y[None,lo:hi]).abs()<=12)&((x[a:b,None]-x[None,lo:hi]).abs()<=12)
        tiles.append((a,b,lo,hi,allowed))
    return tiles

def propagate(target,memory,tiles):
    features=torch.stack([f for f,_ in memory])
    masks=torch.stack([m for _,m in memory])
    parts=[]
    for a,b,lo,hi,allowed in tiles:
        keys=features[:,lo:hi].reshape(-1,target.shape[1])
        affinity=(target[a:b]@keys.T).reshape(b-a,len(memory),hi-lo)
        affinity.div_(.1).exp_().masked_fill_(~allowed[:,None,:],0)
        scores=affinity.flatten(1)
        threshold=scores.topk(5,sorted=False).values.amin(1,keepdim=True)
        scores.masked_fill_(scores<threshold,0)
        scores.div_(scores.sum(1,keepdim=True))
        parts.append(scores@masks[:,lo:hi].reshape(-1,masks.shape[-1]))
    return torch.cat(parts)

def harden(soft,h,w):
    maps=F.interpolate(soft.T.reshape(1,-1,h,w),size=(h*14,w*14),mode='bilinear',align_corners=False)[0]
    maps=maps-maps.amin((1,2),keepdim=True)
    maps=maps/maps.amax((1,2),keepdim=True).clamp_min(1.e-20)
    return maps.argmax(0).byte().cpu().numpy()

def png(arr,size,path):
    pred=np.asarray(Image.fromarray(arr).resize(size,Image.Resampling.NEAREST))
    if not cv2.imwrite(str(path),pred,[cv2.IMWRITE_PNG_COMPRESSION,1]):
        raise OSError(path)

def load_rgb(p,size):
    a=cv2.imread(str(p))
    if a is None:raise OSError(p)
    return cv2.cvtColor(cv2.resize(a,size,interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)

def sequence(name,spec,bb,tails):
    start=time.time()
    ids=spec['frames'];w,h=spec['grid_wh']
    size=tuple(spec['size'])
    with Image.open(DATA/'Annotations/480p'/name/(ids[0]+'.png')) as im:
        first=np.asarray(im.resize((w,h),Image.Resampling.NEAREST)).copy()
    seed=F.one_hot(torch.from_numpy(first).cuda().long().flatten(),1+max(spec['objects'])).float()
    tiles=allowed_tiles(h,w)
    firstpair={};previous={k:deque(maxlen=7) for k in tails}
    for key in tails:(OUT/'masks'/key/name).mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(6) as io:
        for a in range(0,len(ids),6):
            frames=ids[a:a+6]
            rgbs=list(io.map(lambda i:load_rgb(DATA/'JPEGImages/480p'/name/(i+'.jpg'),(w*14,h*14)),frames))
            batch=torch.from_numpy(np.stack(rgbs)).cuda()
            writes=[]
            for key,features in feature_batch(batch,bb,tails):
                for j,(idx,tok) in enumerate(zip(frames,features,strict=True)):
                    if a+j==0:
                        firstpair[key]=(tok.clone(),seed)
                        continue
                    soft=propagate(tok,[firstpair[key],*previous[key]],tiles)
                    previous[key].append((tok,soft))
                    arr=harden(soft,h,w)
                    writes.append(io.submit(png,arr,size,OUT/'masks'/key/name/(idx+'.png')))
            for f in writes:f.result()
    write(OUT/'predicted'/(name+'.json'),dict(sequence=name,begin=start,end=time.time(),predictions=(len(ids)-1)*len(tails),weights=list(tails)))
    print(name,len(ids),round(time.time()-start,2),flush=True)

@torch.inference_mode()
def run(worker):
    start=time.time();cfg=read(OUT/'protocol.json')
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    bb,tails=models(cfg)
    for name,s in cfg['sequences'].items():
        if s['worker']==worker and not (OUT/'predicted'/(name+'.json')).exists():
            sequence(name,s,bb,tails)
    write(OUT/f'worker{worker}.json',dict(begin=start,end=time.time(),peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                                          protocol_sha256=sha(OUT/'protocol.json')))
if __name__=='__main__':run(int(sys.argv[1]))
