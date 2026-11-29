"""Strict, embedded glTF 2.0 reader for the selected opaque static scenes."""
import hashlib
import io
import json
import struct
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

class Unsupported(ValueError):
    pass

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

class Scene:
    def __init__(self,path):
        with open(path,'rb') as f:
            magic,version,total=struct.unpack('<4sII',f.read(12))
            if magic!=b'glTF' or version!=2: raise Unsupported('not glTF2')
            n,typ=struct.unpack('<II',f.read(8))
            self.doc=d=json.loads(f.read(n))
            n,typ=struct.unpack('<II',f.read(8))
            self.raw=f.read(n)
        if d.get('animations') or d.get('skins'): raise Unsupported('animated or skinned')
        if len(d.get('buffers',[]))!=1 or d['buffers'][0].get('uri'): raise Unsupported('external buffer')
        supported={'KHR_materials_unlit','KHR_mesh_quantization'}
        if set(d.get('extensionsUsed',[]))-supported: raise Unsupported('unsupported glTF extension')
        if any(m.get('alphaMode','OPAQUE')!='OPAQUE' for m in d.get('materials',[])): raise Unsupported('non-opaque')
        self.images=[]
        if len(d.get('images',[]))>128: raise Unsupported('texture count budget')
        pixels=0
        for spec in d.get('images',[]):
            if 'bufferView' not in spec: raise Unsupported('external texture')
            v=d['bufferViews'][spec['bufferView']];off=v.get('byteOffset',0)
            with Image.open(io.BytesIO(self.raw[off:off+v['byteLength']])) as im:
                pixels+=im.width*im.height
                if pixels>48_000_000:raise Unsupported('decoded texture budget')
                self.images.append(np.asarray(im.convert('RGB')))
        self.materials=d.get('materials',[])+[{}]
        for m in self.materials:
            infos=[m.get(k) for k in ('normalTexture','occlusionTexture','emissiveTexture')]
            pbr=m.get('pbrMetallicRoughness',{})
            infos += [pbr.get(k) for k in ('baseColorTexture','metallicRoughnessTexture')]
            if any(x and x.get('texCoord',0)!=0 for x in infos):raise Unsupported('non-primary UV set')
        verts=[];normals=[];uvs=[];colors=[];faces=[];mats=[];self.parts=[]; nv=nf=0
        def visit(i,world,seen):
            nonlocal nv,nf
            if i in seen: raise Unsupported('cyclic scene')
            node=d['nodes'][i]
            if 'matrix' in node: M=np.array(node['matrix']).reshape(4,4).T
            else:
                M=np.eye(4);M[:3,:3]=Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix()@np.diag(node.get('scale',[1]*3))
                M[:3,3]=node.get('translation',[0]*3)
            M=world@M
            if 'mesh' in node:
                for pi,pr in enumerate(d['meshes'][node['mesh']]['primitives']):
                    if pr.get('mode',4)!=4 or pr.get('targets'): raise Unsupported('non-static triangles')
                    attr=pr['attributes'];v=self.access(attr['POSITION']).astype(np.float32)
                    tri=(self.access(pr['indices']).flatten() if 'indices' in pr else np.arange(len(v))).reshape(-1,3)
                    if not len(tri):continue
                    if nf+len(tri)>600000 or nv+len(v)>1600000:raise Unsupported('per-asset geometry memory budget')
                    if tri.max()>=len(v):raise Unsupported('invalid index')
                    pos=(v@M[:3,:3].T+M[:3,3]).astype('f')
                    nrm=np.zeros_like(pos) if 'NORMAL' not in attr else unit(self.access(attr['NORMAL'])@np.linalg.pinv(M[:3,:3])).astype('f')
                    uv=self.access(attr['TEXCOORD_0']).astype('f') if 'TEXCOORD_0' in attr else np.zeros((len(v),2),'f')
                    col=self.access(attr['COLOR_0'])[:,:3].astype('f') if 'COLOR_0' in attr else np.ones_like(pos)
                    mi=pr.get('material',len(self.materials)-1)
                    if 'TEXCOORD_0' not in attr and 'Texture' in json.dumps(self.materials[mi]):raise Unsupported('textured primitive lacks UV')
                    if not all(np.isfinite(a).all() for a in (pos,nrm,uv,col)):raise Unsupported('non-finite geometry')
                    verts.append(pos);normals.append(nrm);uvs.append(uv);colors.append(col);faces.append(tri.astype('i')+nv)
                    mats.append(np.full(len(tri),mi,'i'))
                    self.parts.append([i,node['mesh'],pi,nf,len(tri),nv,len(v)])
                    nv+=len(v);nf+=len(tri)
            for child in node.get('children',[]):visit(child,M,seen|{i})
        for i in d['scenes'][d.get('scene',0)]['nodes']:visit(i,np.eye(4),set())
        if not faces:raise Unsupported('empty scene')
        self.v=np.concatenate(verts); self.faces=np.concatenate(faces)
        self.n=np.concatenate(normals);self.uv=np.concatenate(uvs);self.color=np.concatenate(colors);self.mat=np.concatenate(mats)
        self.center=(self.v.min(0)+self.v.max(0))*.5
        self.v-=self.center
        self.radius=float(np.linalg.norm(self.v,axis=1).max())
        if self.radius<1e-10: raise Unsupported('zero radius')
        self.v/=self.radius
        self.diagonal=float(np.linalg.norm(np.ptp(self.v,axis=0)))
        self.raw=None

    def access(self,i):
        a=self.doc['accessors'][i]
        if 'sparse' in a or 'bufferView' not in a:raise Unsupported('sparse accessor')
        v=self.doc['bufferViews'][a['bufferView']]
        kind={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]
        dt=np.dtype(kind); width={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        stride=v.get('byteStride',dt.itemsize*width)
        out=np.ndarray((a['count'],width),dt,buffer=self.raw,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(stride,dt.itemsize))
        if a.get('normalized') and dt.kind!='f':
            return np.maximum(out.astype('f')/np.iinfo(dt).max,-1)
        return out

    def geometry_key(self):
        # Sorted normalized quantized vertex set: independent of vertex or triangle order.
        v=np.unique(np.rint(self.v*10000).astype('<i2'),axis=0)
        return hashlib.sha256(v.tobytes()).hexdigest()

    def texture_key(self):
        return sorted({hashlib.sha256(a.tobytes()).hexdigest() for a in self.images if a.size>4096})

    def occupancy_key(self):
        # Compare occupied coarse cells, including face centroids to address remeshing.
        centers=self.v[self.faces].mean(axis=1)
        q=np.floor((np.concatenate([self.v,centers])+1)*12).astype(int).clip(0,23)
        occ=np.zeros(24**3,bool);occ[(q[:,0]*24+q[:,1])*24+q[:,2]]=1
        return np.packbits(occ).tobytes()
