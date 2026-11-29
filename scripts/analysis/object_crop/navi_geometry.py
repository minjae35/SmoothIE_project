"""Materialize common subpixel correspondences on the locked evaluation panel."""
from functools import lru_cache
import hashlib
import json
import numpy as np
from common import MANIFEST,WORK,OUT,dump
from navi_crop import get_geometry
from navi_panel import NAV,mk_paths
from point_manifest import direction
def run():
    meta=json.loads((MANIFEST/'navi_frames.json').read_text())
    frames=json.loads((MANIFEST/'navi_required.json').read_text())
    panel=json.loads((MANIFEST/'navi_pairs.json').read_text())
    @lru_cache(maxsize=64)
    def get(k):return get_geometry(k,meta,frames)
    xy=[]; offsets=[0]; peak=0.
    for row in panel:
        a,b=(mk_paths(row['scene'],row[k])['rgb'] for k in ('a','b'))
        for src,tgt,col in [(a,b,'n_ab'),(b,a,'n_ba')]:
            n,_,_,pts=direction(get(src),get(tgt),True)
            assert n==row['crop'][col]
            for k,uv in ((src,pts[:,:2]),(tgt,pts[:,2:])):
                if len(uv):
                    mat=np.array(meta[k]['A']); h=np.column_stack((uv,np.ones(n)))
                    peak=max(peak,float(np.abs((h@np.linalg.inv(mat).T)@mat.T-h).max()))
            xy.append(pts);offsets.append(offsets[-1]+n)
    path=WORK/'panel_correspondences.npz'
    np.savez_compressed(path,xy=np.concatenate(xy),offset=np.array(offsets,'i'))
    dump(OUT/'geometry_record.json',dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),ordered_pairs=len(panel),directions=len(offsets)-1,correspondences=offsets[-1],order='navi_pairs.json order, forward then reverse',columns=['source_x','source_y','target_x','target_y'],max_affine_roundtrip_px=peak))
if __name__=='__main__':run()
