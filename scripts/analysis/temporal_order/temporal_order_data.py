"""Build the registered HMDB source split and order masks on CPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import itertools
import json
import unicodedata

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
AN = ROOT/'outputs/smoothie_analysis'
OUT = AN/'temporal_order_layer'
VIDEO = Path('/workspace/datasets/HMDB51/videos')
PERMS = [(0,*p,4) for p in itertools.permutations([1,2,3])]


def read(p):
    return json.loads(p.read_text())


def write(name, value):
    path = OUT/name
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(value,allow_nan=False)+'\n')
    temp.replace(path)


def source(r):
    return unicodedata.normalize('NFKC',r['source']).strip().casefold()


def split():
    lock = read(AN/'instance_aware/hmdb51_lock.json')
    ev = set(map(source,lock['eval']))
    train,probe = [],[]
    for i,r in enumerate(lock['fit']):
        key = source(r)
        if key in ev:
            continue
        h = hashlib.sha256(('SmoothIE-order-v1/'+key).encode()).digest()
        (train if int.from_bytes(h[:8],'big')%3 else probe).append(i)
    assert len(train)==1259 and len(probe)==572
    return lock,train,probe


def scan(row):
    cap = cv2.VideoCapture(str(VIDEO/row['class']/row['filename']))
    fps = cap.get(cv2.CAP_PROP_FPS)
    thumbs = []
    while True:
        ok,frame = cap.read()
        if not ok:break
        thumbs.append(cv2.resize(frame,(32,32),interpolation=cv2.INTER_AREA)[:,:,::-1])
    cap.release()
    if not np.isfinite(fps) or fps<=0 or not thumbs:
        return []
    stride = max(1,round(fps/8))
    count = len(thumbs)-4*stride
    if count<1:return []
    raw = np.stack(thumbs)
    channels = (raw//16+np.array([0,16,32],np.uint8)).reshape(len(raw),-1)
    hist = np.stack([np.bincount(v,minlength=48) for v in channels]).astype(float)/1024
    cut = np.abs(np.diff(hist,axis=0)).sum(1)/6 > .5
    windows = []
    for start in np.unique(np.linspace(0,count-1,min(16,count)).round().astype(int)):
        slots = start+stride*np.arange(5)
        if cut[start:slots[-1]].any():continue
        x = raw[slots].astype(np.float64)/255
        d = np.abs(x[:,None]-x[None,:]).mean(axis=(2,3,4))
        adj = d[np.arange(4),np.arange(1,5)]
        m = np.median(adj)
        if m<2/255 or adj.max()>4*m or np.min(d[np.triu_indices(5,k=2)])<=.5*m:continue
        flags = [bool(d[p[:-1],p[1:]].sum()>1.25*adj.sum()) for p in PERMS[1:]]
        if any(flags):windows.append(dict(slots=slots.tolist(),neg=flags))
    return windows


def manifest(rows,role):
    with ThreadPoolExecutor(8) as pool:
        groups = list(tqdm(pool.map(scan,rows),total=len(rows),desc=role,mininterval=10))
    return [dict(clip=i,source=source(rows[i]),**w) for i,ws in enumerate(groups) for w in ws]


if __name__=='__main__':
    cv2.setNumThreads(1)
    lock,train,probe=split()
    rows=[lock['fit'][i] for i in train]
    wins=manifest(rows,'SSL window masks')
    write('ssl_windows.json',wins)
    write('roles.json',dict(ssl=train,probe=probe))
    nsrc=len({w['source'] for w in wins})
    write('eligibility.json',dict(windows=len(wins),sources=nsrc,clips=len({w['clip'] for w in wins}),
        candidate_clips=len(rows),candidate_sources=len(set(map(source,rows))),pass_registered_minimum=len(wins)>=4096 and nsrc>=200,
        spec_sha256=hashlib.sha256((ROOT/'docs/plans/temporal_order_layer_comparison.md').read_bytes()).hexdigest()))
