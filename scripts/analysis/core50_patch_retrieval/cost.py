import json, time
from pathlib import Path
import numpy as np
import torch
from matcher import symmetric_chamfer
from collections import Counter
out=Path('outputs/smoothie_analysis/core50_patch_retrieval')
raw=json.loads(Path('outputs/smoothie_analysis/selective_seed0/dev_lock.json').read_text())
rows=raw['core'];offset=len(raw['abo'])
masks=np.load('/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache/real_valid.npy',mmap_mode='r')[offset:]
assert masks.shape==(len(rows),24,24) and masks.all()
c=Counter((r['category'],r['session']) for r in rows)
pairs=sum(c[k,2]*(c[k,4]+c[k,6]) for k in (2,5,8))
torch.manual_seed(0);torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
q=torch.nn.functional.normalize(torch.randn(8,576,768,device='cuda'),dim=-1).half()
g=torch.nn.functional.normalize(torch.randn(32,576,768,device='cuda'),dim=-1).half()
ref=q[0].float()@g[0].float().T
expected=(ref.amax(0).mean()+ref.amax(1).mean())/2
assert (symmetric_chamfer(q,g)[0,0]-expected).abs().item()<1e-4
torch.cuda.synchronize();a=time.perf_counter()
for i in range(64):symmetric_chamfer(q,g)
torch.cuda.synchronize();t=(time.perf_counter()-a)/64
data=dict(pairs=pairs,frames=len(rows),n_gallery=sum(r['session']==2 for r in rows),n_query=sum(r['session']!=2 for r in rows),
 valid_tokens_per_image=576,seconds_per_256_pairs=t,
 expected_wall_matching_s_2gpu=2*pairs*t/256,benchmark_peak_bytes=torch.cuda.max_memory_allocated(),at=time.time())
(out/'cost.json').write_text(json.dumps(data,indent=1));print(data)
