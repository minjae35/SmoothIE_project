from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from pilot import *
from pilot_smooth_distill import train_views
from pilot_whole_partial import load_manifest,official_crop
from train_instance_aware import FourBlockStudent,encode_chunks
from eval_instance_aware_retrieval import load_student
from smoothie.models.smoothie import normalize_uint8
from cache_anchor_motion import sha256,PROPOSED_SHA

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start=monotonic()
    sched,keys,squares,ends=layout()
    index={k:i for i,k in enumerate(keys)}
    views=train_views(load_manifest())
    with np.load(AN/'smooth_distill/teacher_features.npz') as f: cached=f['frozen']
    assert len(views)==len(cached)==7095
    saved={(r['spin_id'],r['azimuth']):v for r,v in zip(views,cached)}
    expected=read(AN/'instance_aware/multiview_lock.json')['eval']
    assert not {r['spin_id'] for r in expected}&set(k[0] for k in keys)
    # The objective needs historical Proposed for coarse angles and within-view scale only.
    teacher_keys=sorted({(w['spin_id'],a) for batch in sched['batches'] for w in batch for a in [*w['slots'],*w['variance']]})
    missing=[k for k in keys if k not in saved]
    assert set(teacher_keys)<=set(keys)
    frozen_path=Path('/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')
    assert sha256(frozen_path)=='0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
    prop=AN/'smooth_distill/proposed.pt'
    assert sha256(prop)==PROPOSED_SHA
    device=torch.device('cuda:0')
    frozen=FourBlockStudent().to(device).eval().requires_grad_(False)
    teacher=load_student(prop,device,False)
    assert not any(p.requires_grad for m in (frozen,teacher) for p in m.parameters())
    features=np.empty((len(keys),768),np.float32)
    for k in set(keys)&saved.keys(): features[index[k]]=saved[k]
    dest=np.empty((len(teacher_keys),768),np.float32)
    # A frozen-only forward uses the same FP32 final-token path as cached holdout.
    with ThreadPoolExecutor(12) as pool,torch.inference_mode():
        for need,model,out,is_frozen in [(missing,frozen,features,True),(teacher_keys,teacher,dest,False)]:
            for i in range(0,len(need),128):
                sub=need[i:i+128]
                im=np.stack(list(pool.map(lambda k:official_crop(*k,squares[k[0]]),sub)))
                if is_frozen:
                    img=torch.from_numpy(im).permute(0,3,1,2).contiguous()
                    z=model.backbone.forward_features(normalize_uint8(img,device))['x_norm_clstoken']
                    out[[index[k] for k in sub]]=torch.nn.functional.normalize(z.float(),dim=1).cpu().numpy()
                else:
                    out[i:i+len(sub)]=encode_chunks(model,im,device,False).cpu().numpy()
            print('frozen' if is_frozen else 'proposed',len(need),flush=True)
    assert np.allclose(np.linalg.norm(features,axis=1),1,atol=3e-6)
    with (OUT/'fit_features.npz').open('xb') as f:
        np.savez(f,frozen=features,teacher=dest,teacher_indices=[index[k] for k in teacher_keys],ends=ends,
                 spins=[k[0] for k in keys],az=[k[1] for k in keys])
    save('cache.json',dict(frozen_fit_cache_hits=len(keys)-len(missing),frozen_fit_new=len(missing),reference_only_new=len(teacher_keys),seconds=monotonic()-start,frozen_sha256=sha256(frozen_path),proposed_sha256=sha256(prop)))
if __name__=='__main__': main()
