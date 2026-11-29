"""Shared NAVI input and GT retrieval. No model or scoring dependency."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from common import WORK,MANIFEST,OUT,dump,nearest_indices,valid_patches
from navi_panel import mk_paths,NAV,rt

class NaviPairs:
    def __init__(self):
        self.items=json.loads((MANIFEST/'navi_pairs.json').read_text())
        self.frames=json.loads((MANIFEST/'navi_frames.json').read_text())
        self.original=json.loads((MANIFEST/'navi_required.json').read_text())
        with np.load(WORK/'panel_correspondences.npz',allow_pickle=False) as f:
            self.xy=f['xy']; self.offset=f['offset']

    def rgb_path(self,key):
        return WORK/'navi'/(key+'.png')

    def view(self,key):
        m=self.frames[key]; original=self.original[key]['frame']
        if m.get('empty'):
            return dict(available=False,reason='empty native foreground mask',rgb=None)
        rgb=cv2.cvtColor(cv2.imread(str(self.rgb_path(key))),cv2.COLOR_BGR2RGB)
        _,inside=nearest_indices(m['box'],original['image_size'])
        R,t=rt(original)
        return dict(available=True,rgb=rgb,sensor_valid=inside,valid_patches=valid_patches(inside),K=np.array(m['K']),R=R,t=t)

    def __getitem__(self,i):
        row=self.items[i]
        keys=[mk_paths(row['scene'],row[k])['rgb'] for k in ('a','b')]
        a,b,c=self.offset[2*i:2*i+3]
        return dict(id=row['id'],object_id=row['obj'],angle_bin=row['bin'],views=[self.view(k) for k in keys],
                    forward=self.xy[a:b],reverse=self.xy[b:c],eligible=row['crop']['eligible'])

def validate():
    dataset=NaviPairs();index=[];max_err=0.
    for k,m in sorted(dataset.frames.items()):
        p=dataset.rgb_path(k);d=dataset.view(k)
        if not d['available']:
            index.append(dict(key=k,available=False,reason=d['reason']))
            continue
        assert d['rgb'].shape==(336,336,3)
        assert abs(d['sensor_valid'].mean()+m['pad']-1)<1e-8
        index.append(dict(key=k,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
    for i,r in enumerate(dataset.items):
        a,b,c=dataset.offset[2*i:2*i+3]
        assert (b-a,c-b)==(r['crop']['n_ab'],r['crop']['n_ba'])
    dump(MANIFEST/'navi_rgb_index.json',dict(root=str(WORK/'navi'),models=['Frozen','Correspondence Control','Local Smoothness','Global Smoothness'],file_suffix='.png',rgb=index))
if __name__=='__main__':validate()
