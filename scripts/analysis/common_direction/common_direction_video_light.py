"""Encode the locked HMDB development queries under the existing lighting condition."""
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEST = Path('outputs/smoothie_analysis/common_direction_robustness')
PROTOCOL_SHA = '5e6a0f59715878c7a1a0a79d2abb356ae163ba24478aa08db9792d103f344413'


def extract():
    import cv2
    import numpy as np
    import torch
    from torchvision.transforms.functional import normalize
    from common_direction_fit import EV, PREV, AN, FormationEncoder, MEAN, STD, sha, read
    from eval_instance_aware_hmdb51 import grab, VIDEO_ROOT
    from eval_formation_ssl import pixels
    from tqdm import tqdm

    assert sha(DEST/'protocol.json') == PROTOCOL_SHA
    protocol = read(DEST/'protocol.json')
    for name, digest in protocol['inputs'].items():
        assert sha(Path(name)) == digest, name
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1
    lock = read(AN/'instance_aware/hmdb51_lock.json')
    fit, rows = lock['fit'], lock['eval']
    key = lambda r: (r['class'], r['source'])
    assert set(map(key, fit)).isdisjoint(map(key, rows))
    assert len(rows) == 1196 and len(fit) == 2374
    cache = np.load(EV/'C_video.npy', mmap_mode='r').reshape(-1,8,768)[len(fit):]
    ck = torch.load(PREV/'C.pt', weights_only=True, map_location='cpu')
    assert (ck['arm'], ck['step'], ck['seed']) == ('C',15360,0)
    net = FormationEncoder().eval().requires_grad_(False).to('cuda',memory_format=torch.channels_last)
    net.load_state_dict(ck['model'])
    light = torch.linspace(.45,1,224).view(1,1,1,224)
    def encode(x):
        x = normalize(x.cuda().contiguous(memory_format=torch.channels_last),MEAN,STD)
        with torch.autocast('cuda',torch.bfloat16):
            return net.encode(x).cpu().numpy().reshape(-1,8,768)
    minimum, max_abs = 1., 0.
    out = np.empty_like(cache)
    with ThreadPoolExecutor(8) as pool, torch.inference_mode():
        for i in tqdm(range(-(len(fit)%8), len(rows),8), mininterval=15):
            start, end = max(i,0),min(i+8,len(rows))
            paths = [str(VIDEO_ROOT/r['class']/r['filename']) for r in rows[start:end]]
            clips = list(pool.map(grab,paths))
            assert all(x is not None and len(x)==8 for _,x,_ in clips)
            # Reproduce historical batch shape at the partition boundary without loading fit pixels.
            pad = start-i
            frames = [x for _,x,_ in clips]
            rgb = pixels(np.concatenate([frames[0]]*pad+frames))
            clean = encode(rgb)[pad:]
            ref = cache[start:end]
            cosine = (clean*ref).sum(-1)/(np.linalg.norm(clean,axis=-1)*np.linalg.norm(ref,axis=-1))
            minimum = min(minimum,float(cosine.min()))
            max_abs = max(max_abs,float(np.max(np.abs(clean-ref))))
            assert minimum > .99995, (i,minimum)
            out[start:end] = encode(rgb*light)[pad:]
    assert np.isfinite(out).all()
    np.save(DEST/'C_video_light.npy',out)
    (DEST/'video_parity.json').write_text(json.dumps(dict(min_cosine=minimum,max_abs=max_abs,
        sha256=sha(DEST/'C_video_light.npy'),frames=len(rows)*8))+'\n')


def launch():
    ledger = DEST/'gpu.json'
    with ledger.open('x') as f:
        json.dump(dict(status='reserved',limit=.25),f)
    start = time.monotonic()
    p = subprocess.Popen([sys.executable,__file__,'encode'],start_new_session=True,
                         env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
    status = 'failed'
    try:
        status = 'complete' if p.wait(timeout=870)==0 else 'failed'
    except subprocess.TimeoutExpired:
        status = 'budget_stop'
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
        ledger.write_text(json.dumps(dict(status=status,devices=1,limit=.25,
            gpu_hours=(time.monotonic()-start)/3600,protocol_sha=PROTOCOL_SHA))+'\n')
    if status != 'complete':
        raise SystemExit(status)


if __name__ == '__main__':
    extract() if sys.argv[1:]==['encode'] else launch()
