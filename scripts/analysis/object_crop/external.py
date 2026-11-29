import base64
import hashlib
import io
from pathlib import Path
import numpy as np
import trimesh
from common import MANIFEST,dump
from catalog import gate
from navi_panel import members

def run():
    gate(); records=[]
    def add(key,v,faces):
        v=np.array(v,dtype='f');v-=(v.min(0)+v.max(0))*.5;v/=np.linalg.norm(v,axis=1).max()
        h=hashlib.sha256(np.unique(np.rint(v*10000).astype('<i2'),axis=0).tobytes()).hexdigest()
        xyz=np.concatenate([v,v[faces].mean(axis=1)]) if faces is not None else v
        q=np.floor((xyz+1)*12).astype(int).clip(0,23)
        occ=np.zeros(24**3,bool);occ[(q[:,0]*24+q[:,1])*24+q[:,2]]=1
        records.append(dict(source=key,key=h,occupancy=base64.b64encode(np.packbits(occ)).decode()))
    for p in sorted(Path('/workspace/datasets/ABO/3dmodels').rglob('*.glb')):
        mesh=trimesh.load(p,force='scene',skip_materials=True,process=False).to_geometry()
        add(str(p),mesh.vertices,mesh.faces)
    def handle(k,m,t):
        if '/3d_scan/' in k and k.endswith('.obj'):
            lines=(line[2:] for line in t.extractfile(m) if line.startswith(b'v '))
            v=np.loadtxt(lines,dtype=np.float32,usecols=(0,1,2))
            add(k,v,None)
    members(handle)
    dump(MANIFEST/'external_fingerprints.json',records)
if __name__=='__main__':run()
