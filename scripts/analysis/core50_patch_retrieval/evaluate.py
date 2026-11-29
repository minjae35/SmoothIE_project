"""One exhaustive patch retrieval pass, retaining image-pair scores and query APs."""
import sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from lock import ROOT,PREV,OUT,read,sha,write
from matcher import symmetric_chamfer
sys.path.insert(0,str(ROOT/'scripts/analysis/selective_seed0'))
from dev_eval import Endpoints,DATA
from smoothie.metrics.retrieval import TIE_TOLERANCE,average_precision

@torch.inference_mode()
def run(arm):
    begin=time.time()
    rule=read(OUT/'protocol.json')
    assert rule['matcher_sha256']==sha(Path(__file__).with_name('matcher.py'))
    assert TIE_TOLERANCE==rule['tie_tolerance']
    if arm!='frozen':assert sha(PREV/arm/'checkpoint.pt')==rule['checkpoint_sha256'][arm]
    meta=read(PREV/'dev_lock.json');rows=meta['core'];offset=len(meta['abo'])
    images=np.load(DATA/'real_rgb.npy',mmap_mode='r')[offset:]
    mask=np.load(DATA/'real_valid.npy',mmap_mode='r')[offset:]
    assert len(images)==len(rows)==13491 and mask.all()
    model=Endpoints([arm])
    bank=torch.empty((len(rows),576,768),device='cuda',dtype=torch.float16)
    prior=np.load(DATA/(arm+'_pooled.npy'),mmap_mode='r')[offset:]
    parity=[]
    for a in range(0,len(images),32):
        rgb=torch.from_numpy(images[a:a+32].copy()).cuda()
        for _,tokens in model.features(rgb):
            unit=F.normalize(tokens,dim=-1)
            bank[a:a+len(rgb)]=unit.half()
            if a%1024==0:
                parity.extend(F.cosine_similarity(unit.mean(1),torch.from_numpy(prior[a:a+len(rgb)].copy()).cuda(),dim=-1).cpu().tolist())
    assert min(parity)>.999, min(parity)
    torch.cuda.synchronize();encoded=time.time()
    cat=np.array([r['category'] for r in rows]);session=np.array([r['session'] for r in rows])
    obj=np.array([r['object_id'] for r in rows])
    ap=np.full(len(rows),np.nan);r1=ap.copy();pairs=0
    folder=OUT/arm;folder.mkdir(exist_ok=True)
    for c in rule['categories']:
        qi=np.flatnonzero((cat==c)&np.isin(session,rule['query_sessions']))
        gi=np.flatnonzero((cat==c)&(session==rule['gallery_session']))
        query=bank[qi];gallery=bank[gi]
        scores=torch.empty((len(qi),len(gi)),device='cuda',dtype=torch.float32)
        for a in range(0,len(qi),8):
            for b in range(0,len(gi),32):
                scores[a:a+8,b:b+32]=symmetric_chamfer(query[a:a+8],gallery[b:b+32])
        matrix=scores.cpu().numpy()
        assert np.isfinite(matrix).all() and np.abs(matrix).max()<1.002
        np.save(folder/f'category_{c}_scores.npy',matrix)
        for idx,row in zip(qi,matrix,strict=True):
            relevant=obj[gi]==obj[idx]
            buckets=np.round(row/TIE_TOLERANCE)*TIE_TOLERANCE
            order=np.lexsort((relevant.astype(np.int8),-buckets))
            ap[idx]=average_precision(relevant[order])
            r1[idx]=relevant[row>=row.max()-TIE_TOLERANCE].all()
        pairs+=matrix.size
        print(arm,'category',c,'completed',time.time()-begin,flush=True)
    query_ids=np.flatnonzero(session!=rule['gallery_session'])
    assert np.isfinite(ap[query_ids]).all() and pairs==rule['cost']['pairs']
    np.savez(folder/'query_scores.npz',core_row_index=query_ids,ap=ap[query_ids],r1=r1[query_ids])
    per={};by_session={}
    for o in sorted(set(obj)):
        by_session[o]={}
        for s in rule['query_sessions']:
            ix=(obj==o)&(session==s);by_session[o][s]=[ap[ix].mean(),r1[ix].mean()]
        ma,ra=np.mean(list(by_session[o].values()),axis=0)
        per[o]=dict(mAP=ma,recall_at_1=ra)
    write(folder/'result.json',dict(arm=arm,begin=begin,encoded=encoded,end=time.time(),pairs=pairs,per_object=per,per_object_session=by_session,
         mAP=float(np.mean([r['mAP'] for r in per.values()])),recall_at_1=float(np.mean([r['recall_at_1'] for r in per.values()])),
         prior_pooled_check_min_cosine=min(parity),prior_pooled_check_frames=len(parity),
         peak_gpu_bytes=torch.cuda.max_memory_allocated(),protocol_sha256=sha(OUT/'protocol.json')))
if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    for arm in sys.argv[1:]:run(arm)
