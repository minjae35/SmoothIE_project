"""Filter cached CO3Dv2 rows by provider roles and verify observed motion."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from prepare_smooth_representation_main import DATA, DEST
from smooth_representation_data import CO, read, sha256

OUT = DEST.parent / "object_aware_seed0"


def pose(row):
    v = row["viewpoint"]
    r = np.array(v["R"])
    return r, -r @ np.array(v["T"])


def read_gray(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    return cv2.resize(im, (round(256*w/max(w,h)), round(256*h/max(w,h))), interpolation=cv2.INTER_AREA)


def verified(frames):
    time = np.diff([r["frame_timestamp"] for r in frames])
    if min(time) <= 0 or max(time) > 1:
        return
    poses = [pose(r) for r in frames]
    angles = [np.degrees(np.arccos(np.clip((np.trace(r.T@s)-1)/2, -1, 1))) for (r,_),(s,_) in zip(poses,poses[1:])]
    delta = np.diff([c for _,c in poses], axis=0)
    if not (min(angles)>=1 and max(angles)<=15 and min(angles)/max(angles)>=.5 and
            delta[0]@delta[1] >= .8*np.prod(np.linalg.norm(delta,axis=1)) and np.linalg.norm(delta,axis=1).min()>1e-6):
        return
    images = [read_gray(CO/r["image"]["path"]) for r in frames]
    masks = [read_gray(CO/r["mask"]["path"]) for r in frames]
    if len({im.shape for im in images+masks}) != 1:
        return
    points = cv2.goodFeaturesToTrack(images[0], 120, .01, 3, mask=(masks[0]>127).astype('uint8'))
    if points is None:
        return
    alive = np.ones(len(points),bool)
    motion = []
    for i in range(2):
        nxt,good,_ = cv2.calcOpticalFlowPyrLK(images[i], images[i+1], points, None)
        back,ok,_ = cv2.calcOpticalFlowPyrLK(images[i+1], images[i], nxt, None)
        x,y = np.rint(nxt[:,0]).astype(int).T
        h,w = images[0].shape
        alive &= (good.ravel()>0)&(ok.ravel()>0)&(np.linalg.norm((back-points)[:,0],axis=1)<=1)
        alive &= (x>=0)&(y>=0)&(x<w)&(y<h)&(masks[i+1][y.clip(0,h-1),x.clip(0,w-1)]>127)
        motion.append(np.linalg.norm((nxt-points)[:,0],axis=1))
        points = nxt
    if alive.sum()>=12 and all(1<=np.median(v[alive])<=32 for v in motion):
        return dict(degrees=angles,tracks=int(alive.sum()))


def main():
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    rows = read(DATA/'manifest.json')['rows']
    index = {r['path']:i for i,r in enumerate(rows) if r['source']=='co3d'}
    byseq = defaultdict(list)
    original = Counter()
    for cat in sorted({rows[i]['category'] for i in index.values()}):
        provider=CO/cat/'set_lists'
        train=set(); blocked=set()
        for file in sorted(provider.glob('*.json')):
            splits=read(file)
            if 'manyview_dev_' in file.name:
                train.update(v[2] for v in splits['train'])
            else:
                blocked.update(v[2] for v in splits['train'])
            blocked.update(v[2] for tag in ('val','test') for v in splits[tag])
        with gzip.open(CO/cat/'frame_annotations.jgz','rt') as f:
            for ann in json.load(f):
                p=ann['image']['path']
                i=index.get(str(CO/p))
                if i is None:continue
                kind=ann['meta']['frame_type']
                original[rows[i]['role']+'/'+kind]+=1
                if p in train-blocked and kind=='dev_known':
                    byseq[rows[i]['family']].append((i,ann))
    sequences=sorted(byseq,key=lambda k:hashlib.sha256(k.encode()).digest())
    split={s:'monitor' if s in sequences[:3] else 'fit' for s in sequences}
    result={r:dict(rows=[],triples=[]) for r in ['fit','monitor']}
    for seq,items in byseq.items():
        data=result[split[seq]]
        items.sort(key=lambda t:t[1]['frame_timestamp'])
        data['rows'].extend(i for i,_ in items)
        for j in range(0,len(items)-2,3):
            chunk=items[j:j+3]
            proof=verified([ann for _,ann in chunk])
            if proof:data['triples'].append(dict(indices=[i for i,_ in chunk],sequence=seq,**proof))
    result.update(original=original,sequences=split,manifest=sha256(DATA/'manifest.json'))
    (OUT/'motion.json').write_text(json.dumps(result, allow_nan=False))
    print({r:(len(result[r]['rows']),len(result[r]['triples'])) for r in ('fit','monitor')})

if __name__=='__main__':main()
