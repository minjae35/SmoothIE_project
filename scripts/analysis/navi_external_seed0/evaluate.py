"""Score only the locked NAVI pairs; RGB-only encoders and geometry-conditioned metrics."""
import sys,time
from collections import Counter
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from freeze import ROOT,OUT,TRAIN,WORK,read,save,sha,NaviPairs,mk_paths
sys.path.insert(0,str(ROOT/'scripts/analysis/selective_seed0'))
from dev_eval import Endpoints
from surface import sample

def angle(R):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))))

def estimate(X,uv,K,Rtrue,seed):
    def failed(reason):
        return dict(solved=False,reason=reason,rotation_deg=None,penalty_deg=180.,inliers=0)
    if len(np.unique(uv,axis=0))<6:return failed('fewer_than_six_distinct_targets')
    cv2.setRNGSeed(seed)
    try:
        ok,rv,tv,idx=cv2.solvePnPRansac(X,uv,K,None,iterationsCount=1000,reprojectionError=7.,
                confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or idx is None or len(idx)<6:return failed('no_consensus')
        rv,tv=cv2.solvePnPRefineLM(X[idx.ravel()],uv[idx.ravel()],K,None,rv,tv)
        R=cv2.Rodrigues(rv)[0];cam=X@R.T+tv.reshape(3)
        if not np.isfinite(cam).all() or not np.isfinite(R).all():return failed('nonfinite')
        proj=cam@K.T
        proj=proj[:,:2]/np.where(abs(proj[:,2:])>1e-12,proj[:,2:],1e-12)
        n=int(((np.linalg.norm(proj-uv,axis=1)<=7)&(cam[:,2]>0)).sum())
        if n<6:return failed('refined_consensus_below_six')
        deg=angle(R@Rtrue.T)
        return dict(solved=True,rotation_deg=deg,penalty_deg=deg,inliers=n)
    except cv2.error:return failed('opencv_solver_error')

@torch.inference_mode()
def run(names):
    start=time.time()
    cfg=read(OUT/'protocol.json');ds=NaviPairs()
    for name in names:
        ck=TRAIN/name/'checkpoint.pt' if name!='frozen' else ROOT.parent.parent/'root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth'
        assert sha(ck)==cfg['weights'][name]
    keys=cfg['frame_keys'];lookup={k:i for i,k in enumerate(keys)};frames=[]
    models=Endpoints(names)
    bank={name:torch.empty((len(keys),576,768),device='cuda',dtype=torch.float32) for name in names}
    for a in range(0,len(keys),24):
        ims=[]
        for key in keys[a:a+24]:
            v=ds.view(key);ims.append(v.pop('rgb'))
            encoded=np.load(str(WORK/'navi'/key)+'.npy')
            allowed=v['valid_patches']&(encoded[7::14,7::14]>0)
            frames.append((v['K'],v['R'],v['t'],encoded,np.flatnonzero(allowed.ravel())))
        images=torch.from_numpy(np.stack(ims)).cuda()
        for name,tok in models.features(images):bank[name][a:a+len(ims)]=tok
    torch.cuda.synchronize();enc=time.time()
    records={k:[] for k in names};points={k:[] for k in names};worst_gt=0.
    for i in cfg['panel_indices']:
        r=ds.items[i]
        for direction,(s,t) in enumerate([('a','b'),('b','a')]):
            j=2*i+direction
            xy=ds.xy[ds.offset[j]:ds.offset[j+1]]
            si,ti=[lookup[mk_paths(r['scene'],r[k])['rgb']] for k in (s,t)]
            Ks,Rs,ts,d,_=frames[si];Kt,Rt,tt,_,fg=frames[ti]
            x,y=xy[:,:2].astype(int).T
            assert (d[y,x]>0).all() and len(fg)
            z=655350./d[y,x].astype('d')
            X=np.ascontiguousarray(np.c_[xy[:,:2],np.ones(len(xy))]@np.linalg.inv(Ks).T*z[:,None])
            Rgt=Rt@Rs.T
            target=X@Rgt.T+(tt-Rgt@ts)
            reproj=target@Kt.T
            err=float(np.abs(reproj[:,:2]/reproj[:,2:]-xy[:,2:]).max())
            worst_gt=max(err,worst_gt);assert err<.01,err
            uv=torch.from_numpy(xy).cuda()
            centers=torch.from_numpy(np.c_[fg%24,fg//24]*14+7).cuda().float()
            pixel_error=torch.cdist(uv[:,2:].contiguous(),centers)
            correct=pixel_error<=14
            for name in names:
                tok=bank[name]
                def aligned(idx,coords):
                    return sample(tok[idx:idx+1],torch.zeros(len(xy),dtype=torch.long,device='cuda'),coords)
                a=aligned(si,uv[:,:2]);b=aligned(ti,uv[:,2:])
                dist=(a-b).square().sum(1)
                sim=a@F.normalize(tok[ti,fg],dim=1).T
                best=sim.argmax(1)
                epe=pixel_error.gather(1,best[:,None])[:,0]
                pos=sim.masked_fill(~correct,-torch.inf).amax(1)
                neg=sim.masked_fill(correct,-torch.inf).amax(1)
                margin=(pos-neg).masked_fill(~(torch.isfinite(pos)&torch.isfinite(neg)),torch.nan)
                rr=(1/(1+((sim>=pos[:,None])&~correct).sum(1))).masked_fill(~torch.isfinite(pos),0)
                vals=torch.stack([dist,(epe<=14).float(),epe,margin,rr],dim=1).cpu().numpy()
                pred=centers[best].cpu().numpy().astype('d')
                p=estimate(X,pred,Kt,Rgt,j)
                info=dict(index=i,id=r['id'],object=r['obj'],scene=r['scene'],direction=direction,
                          n=len(xy),gallery=len(fg),overlap=r['crop']['overlap'],identity_rotation_deg=angle(Rgt),
                          pose=p,missing_margin=int(np.isnan(vals[:,3]).sum()))
                records[name].append(info);points[name].append(vals)
    for name in names:
        f=OUT/name;f.mkdir(exist_ok=True)
        save(f/'directions.json',records[name])
        values=np.concatenate(points[name]);assert values.shape==(cfg['counts']['points'],5)
        np.savez_compressed(f/'points.npz',values=values,offsets=np.r_[0,np.cumsum([len(a) for a in points[name]])])
        save(f/'execution.json',dict(model=name,group=names,begin=start,encoded=enc,end=time.time(),protocol_sha256=sha(OUT/'protocol.json'),
             max_gt_projection_error_px=worst_gt,columns=['aligned_squared_distance','pck14','endpoint_px','cosine_margin','reciprocal_rank'],
             peak_gpu_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1);run(sys.argv[1:])
