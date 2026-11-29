"""Freeze the one exploratory readout before accessing endpoint features."""
import json, hashlib, time
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[3]
PREV=ROOT/'outputs/smoothie_analysis/selective_seed0'
OUT=ROOT/'outputs/smoothie_analysis/core50_patch_retrieval'
NAMES=('frozen','control','local','global')
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=1,allow_nan=False));tmp.replace(p)
def run():
    src=PREV/'dev_lock.json';rows=read(src)['core']
    previous=read(PREV/'provenance.json')['source_manifest_endpoint_sha256']
    assert sha(src)==previous[str(src.relative_to(ROOT))]
    checkpoints={}
    for k in NAMES[1:]:
        p=PREV/k/'checkpoint.pt';checkpoints[k]=sha(p);assert checkpoints[k]==previous[str(p.relative_to(ROOT))]
    checkpoints['frozen']=sha(Path('/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth'))
    cost=read(OUT/'cost.json')
    data=dict(frozen_at=time.time(),cost=cost,checkpoint_sha256=checkpoints,dev_lock_sha256=sha(src),
        baseline_sha256={k:sha(PREV/k/'real_scores.json') for k in NAMES},
        scoring='Use all 576 valid normalized final DINO patch tokens from the same cached 336px RGB. For every original same-category gallery image compute all patch cosines and average both directed means of nearest-patch cosines. No spatial prior, foreground gate, shortlist or pooled-score fusion.',
        reference='https://openaccess.thecvf.com/content_ICCV_2019/html/Kordopatis-Zilos_ViSiL_Fine-Grained_Spatio-Temporal_Video_Similarity_Learning_ICCV_2019_paper.html',
        precision='Same bf16 autocast encoder as original; L2 normalization in fp32, then fp16 patch GEMM with fp32 accumulation, fp16 dot output and fp32 reductions.',
        gallery_session=2,query_sessions=[4,6],categories=[2,5,8],tie_tolerance=1e-5,
        metrics='Original mAP primary and R@1 secondary. Exact object ID relevance, wrong first in tied 1e-5 AP buckets; every top-tied image must be relevant for R@1. Average queries inside object/session, then equally weight the two sessions and 15 objects.',
        contrasts='Compare each endpoint to its own stored pooling result. For Local vs each comparator report patch difference and the change of this gap vs pooling (interaction). Bootstrap the same 15 paired object indices 10000 times, seed 0, exploratory percentile 95% intervals, no confirmatory gate.',
        no_new_model_updates=True,original_decision='unchanged: 5 of 6, no expansion',matcher_sha256=sha(Path(__file__).with_name('matcher.py')))
    p=OUT/'protocol.json'
    with p.open('x') as f:json.dump(data,f,indent=1)
if __name__=='__main__':run()
