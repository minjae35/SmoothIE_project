"""Measure coverage of the fixed training schedules without creating a model."""
import hashlib
import json
import zipfile
import numpy as np
from common import MANIFEST,OUT,WORK,dump
from training_data import PreparedData

def run():
    schedule=json.loads((MANIFEST/'train_schedule.json').read_text());valid=np.zeros((1024,24),bool)
    for i,u in enumerate(schedule['uids']):
        with zipfile.ZipFile(WORK/'renders/train'/(u+'.zip')) as z:
            meta=json.loads(z.read('meta.json'))
        for bi in range(24):
            counts=[p['n'] for p in meta['pairs'] if p['delta']==5 and p['source'].startswith(f'b{bi:02d}_')]
            assert len(counts)==2;valid[i,bi]=min(counts)>0
    by_seed={}
    for seed in range(3):
        ds=PreparedData(seed);arr=ds.schedule
        good=valid[arr[:,:,0],arr[:,:,1]].sum(1)
        by_seed[seed]=dict(updates_with_0_to_4_valid_bundles=np.bincount(good,minlength=5).tolist())
    ds=PreparedData(0)
    def digest():
        h=hashlib.sha256()
        for obj in ds[0]:
            h.update(obj['rgb'].tobytes());h.update(obj['valid_patches'].tobytes())
            for r in obj['relations']:h.update(r['neg'].tobytes());h.update(r['cross_negative'].tobytes())
        return h.hexdigest()
    a,b=digest(),digest();assert a==b
    dump(OUT/'bundle_audit.json',dict(unique_train_bundles=valid.size,small_angle_bidirectional_bundles=int(valid.sum()),
      train_objects_with_bidirectional_small_edges=int(valid.any(1).sum()),schedules=by_seed,repeated_batch_sha256=a))
if __name__=='__main__':run()
