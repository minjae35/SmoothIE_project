"""Native-resolution DAVIS semi-supervised J/F using the archived official metric functions."""
import os,time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from davis_run import OUT,DATA,read,write,sha

@lru_cache(None)
def disk(radius):
    r=int(radius)
    y,x=np.ogrid[-r:r+1,-r:r+1]
    return (x*x+y*y<=r*r).astype(np.uint8)

@lru_cache(None)
def api():
    cfg=read(OUT/'protocol.json')
    source=OUT/'reference/metrics.py'
    assert sha(source)==cfg['sources']['source_sha']['metrics.py']
    code=source.read_text()
    # Use the same discrete Euclidean disk as skimage.morphology.disk.
    stmt='from skimage.morphology import disk'
    assert code.count(stmt)==1
    ns={'disk':disk}
    exec(compile(code.replace(stmt,'pass'),str(source),'exec'),ns)
    return ns['db_eval_iou'],ns['db_eval_boundary']

def score(name,key,spec):
    cv2.setNumThreads(1)
    jaccard,boundary=api()
    base=OUT/'masks'/key/name
    assert len(list(base.glob('*.png')))==len(spec['frames'])-1
    obj=spec['objects'];rows=[]
    for frame in spec['frames'][1:-1]:
        with Image.open(DATA/'Annotations/480p'/name/(frame+'.png')) as im:gt=np.array(im)
        pred=cv2.imread(str(base/(frame+'.png')),cv2.IMREAD_GRAYSCALE)
        assert pred.shape==gt.shape and pred.max()<=max(obj)
        with np.errstate(divide='ignore',invalid='ignore'):
            rows.append([[float(jaccard(gt==i,pred==i)),float(boundary(gt==i,pred==i))] for i in obj])
    data=np.array(rows);assert np.isfinite(data).all() and np.all((data>=0)&(data<=1))
    write(OUT/'scores'/key/(name+'.json'),dict(sequence=name,frames=spec['frames'][1:-1],ids=obj,
        columns=['J','F'],per_frame_object=data.tolist(),object_means=data.mean(0).tolist()))

def run():
    cfg=read(OUT/'protocol.json')
    pending=set(cfg['sequences']);jobs=[]
    with ProcessPoolExecutor(12) as pool:
        while pending or jobs:
            for name in sorted(pending):
                if not (OUT/'predicted'/(name+'.json')).exists():continue
                pending.remove(name)
                for k in cfg['paths']:
                    if not (OUT/'scores'/k/(name+'.json')).exists():
                        jobs.append(pool.submit(score,name,k,cfg['sequences'][name]))
            busy=[]
            for f in jobs:
                if f.done():f.result()
                else:busy.append(f)
            jobs=busy
            if pending or jobs:time.sleep(.75)
    write(OUT/'metrics_finished.json',dict(end=time.time(),models=10,sequences=30))
if __name__=='__main__':run()
