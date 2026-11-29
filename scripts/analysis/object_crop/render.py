"""Produce RGB and geometry from one immutable scene. No neural network is loaded."""
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from common import WORK,OUT,MANIFEST,N,affine,budget,crop_box,rgb_crop,nearest_indices
from gltf_scene import Scene,unit,Unsupported
from shade import shade
from objaverse_sources import DATA
sys.path.insert(0,str(OUT/'runtime_deps'))
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

cv2.setNumThreads(1)
RDIR=WORK/'renders'
RAW=336
F=RAW/2/np.tan(np.radians(20))
DIST=1/np.sin(np.radians(17))
BACKGROUNDS=[(183,189,196),(129,120,111)]
LIGHTS=unit(np.array([[1,2,1],[-1,1.6,.5]],dtype='f'))
GY,GX=np.mgrid[:RAW,:RAW]
RAW_UV=np.column_stack((GX.ravel()+.5,GY.ravel()+.5)).astype('f')
KBASE=np.array([[F,0,RAW/2],[0,F,RAW/2],[0,0,1]],dtype='f')

def camera(az,el):
    a,e=np.radians([az,el])
    eye=DIST*np.array([np.cos(e)*np.sin(a),np.sin(e),np.cos(e)*np.cos(a)])
    forward=unit(-eye)
    right=unit(np.cross(forward,[0,1,0])); down=np.cross(forward,right)
    return eye.astype('f'),np.stack([right,down,forward]).astype('f')

def directions(uv,K,R):
    return np.ascontiguousarray(np.column_stack(((uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv),'f'))).astype('f')@R)

def trace(model,eye,dirs):
    starts=np.broadcast_to(eye,dirs.shape).copy()
    hit=model.run(starts,np.ascontiguousarray(dirs,dtype='f'),output=1)
    ids=hit['primID'].copy()
    ok=hit['geomID']>=0
    ids[~ok]=-1
    weights=np.zeros((len(ids),3),'f')
    weights[ok]=np.column_stack((1-hit['u'][ok]-hit['v'][ok],hit['u'][ok],hit['v'][ok]))
    return ids,weights

def position(s,ids,w):
    return np.einsum('ijk,ij->ik',s.v[s.faces[ids]],w)

def png(a):
    ok,buf=cv2.imencode('.png',cv2.cvtColor(a,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok:raise RuntimeError('PNG encoding')
    return buf.tobytes()

def packed(mask):
    return np.packbits(mask,axis=-1)

def make_view(s,model,az,el,light,bg):
    eye,R=camera(az,el);dirs=directions(RAW_UV,KBASE,R)
    ids,w=trace(model,eye,dirs);hit=ids>=0;rawmask=hit.reshape(RAW,RAW)
    box=crop_box(rawmask)
    if box is None:
        empty=np.zeros((N,N),bool)
        gray=np.full((N,N,3),BACKGROUNDS[bg],np.uint8)
        return dict(eye=eye,R=R,K=KBASE.copy(),box=(0,0,RAW,RAW),A=np.eye(3),mask=empty,inside=~empty,safe=empty,image=gray)
    A=affine(box);K=(A@KBASE).astype('f')
    rgb=np.empty((RAW*RAW,3),np.uint8);rgb[:]=BACKGROUNDS[bg]
    colors,nrm=shade(s,ids[hit],w[hit],-dirs[hit],LIGHTS[light])
    rgb[hit]=colors
    image=np.asarray(rgb_crop(Image.fromarray(rgb.reshape(RAW,RAW,3)),box))
    idx,inside=nearest_indices(box,rawmask.shape)
    mask=rawmask[idx]&inside
    z=np.zeros(len(hit),'f');z[hit]=(position(s,ids[hit],w[hit])-eye)@R[2]
    z=z.reshape(RAW,RAW)[idx];z[~mask]=0
    mat=np.zeros(len(hit),'f');mat[hit]=1+s.mat[ids[hit]];mat=mat.reshape(RAW,RAW)[idx]
    norm=np.zeros((RAW*RAW,3),'f');norm[hit]=nrm;norm=norm.reshape(RAW,RAW,3)[idx]
    kernel=np.ones((3,3),np.uint8)
    jump=(cv2.dilate(z,kernel)-cv2.erode(z,kernel)>.03*z)|(cv2.dilate(mat,kernel)!=cv2.erode(mat,kernel))
    jump|=np.max(cv2.dilate(norm,kernel)-cv2.erode(norm,kernel),axis=2)>.65
    safe=cv2.distanceTransform((mask&~jump).astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)>14
    return dict(eye=eye,R=R,K=K,box=box,A=A,mask=mask,inside=inside,safe=safe,image=image)

def project(X,v):
    cam=(X-v['eye'])@v['R'].T
    uv=cam[:,:2]/np.maximum(cam[:,2,None],1e-10)*np.diag(v['K'])[:2]+v['K'][:2,2]
    return uv,cam[:,2]

def candidates(s,model,v,rng):
    yy,xx=np.where(v['safe'])
    perm=rng.permutation(len(xx))
    # One seed per occupied patch, then distribute them randomly across the image.
    _,distinct=np.unique((yy[perm]//14)*24+xx[perm]//14,return_index=True)
    pick=perm[distinct];rng.shuffle(pick)
    uv=np.column_stack((xx[pick]+.5,yy[pick]+.5)).astype('f')
    if not len(uv): return uv,np.empty(0,'i'),np.empty((0,3),'f'),np.empty((0,3),'f')
    ids,w=trace(model,v['eye'],directions(uv,v['K'],v['R']))
    ok=ids>=0
    return uv[ok],ids[ok],w[ok],position(s,ids[ok],w[ok])

def edges(s,model,src,tgt,source,rng):
    uv,ids,w,X=source
    target,z=project(X,tgt)
    ok=(z>0)&((target>=0)&(target<N)).all(1)
    i,j=np.floor(target).astype(int).clip(0,N-1).T
    available=len(uv);ok&=tgt['safe'][j,i]
    loc=np.flatnonzero(ok)
    if len(loc):
        fid,beta=trace(model,tgt['eye'],directions(target[loc],tgt['K'],tgt['R']))
        yes=fid>=0; nearest=position(s,np.maximum(fid,0),beta)
        err=np.linalg.norm(nearest-X[loc],axis=1)
        # Strict same-primitive agreement avoids joining disconnected coplanar surfaces.
        loc=loc[yes&(fid==ids[loc])&(err<2e-4)]
    if len(loc):
        _,first=np.unique((j[loc]//14)*24+i[loc]//14,return_index=True)
        loc=loc[np.sort(first)][:256]
    # Very grazing triangles can lose precision in float32 barycentric coordinates.
    # Apply the same existing 0.02 px QA limit to each retained observation.
    if len(loc):
        residual=np.max(np.abs(project(X[loc],src)[0]-uv[loc]),axis=1)
        loc=loc[np.isfinite(residual)&(residual<=.02)]
    uv,ids,w,X,target=uv[loc],ids[loc],w[loc],X[loc],target[loc]
    n=len(loc); neg=np.full((n,32),-1,'i2')
    if n:
        # Remove ambiguous visually similar candidates, close 3D points, and overlapping patch supports.
        rgb=tgt['image'][j[loc],i[loc]].astype('f')/255
        pd=np.max(np.abs(target[:,None,:]-target[None,:,:]),axis=2)
        dx=X[:,None,:]-X[None,:,:]
        far=np.einsum('ijk,ijk->ij',dx,dx)>=(.1*s.diagonal)**2
        valid=(pd>=28)&far&(np.max(np.abs(rgb[:,None,:]-rgb[None,:,:]),axis=2)>=.12)
        priority=rng.random((n,n),dtype='f')
        order=np.argsort(np.where(valid,priority,2.),axis=1)[:,:min(n,32)]
        neg[:,:order.shape[1]]=np.where(np.take_along_axis(valid,order,axis=1),order,-1)
    err=0 if n==0 else float(np.max(np.abs(project(X,src)[0]-uv)))
    return dict(xy=np.column_stack([uv,target]).astype('f'),xyz=X.astype('f'),face=ids.astype('i'),bary=w[:,1:].astype('f'),neg=neg),dict(n=n,source_candidates=available,max_source_reprojection_px=err)

def render_asset(row):
    uid=row['uid'];folder=RDIR/row['split'];folder.mkdir(exist_ok=True,parents=True)
    file=folder/(uid+'.zip')
    receipt=MANIFEST/'shards'/(uid+'.json');receipt.parent.mkdir(exist_ok=True,parents=True)
    if file.is_file() and receipt.exists():
        old=json.loads(receipt.read_text())
        with file.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if old['sha256']==digest:return old
        raise RuntimeError('Previously sealed shard changed: '+uid)
    budget(128<<20)
    s=Scene(DATA/row['path'])
    model=EmbreeScene(); mesh=TriangleMesh(model,np.ascontiguousarray(s.v),np.ascontiguousarray(s.faces))
    tmp=file.with_suffix('.partial')
    # Fixed timestamps make byte-wise replay possible across runs.
    meta=dict(uid=uid,split=row['split'],asset_sha256=row['sha256'],center=s.center.tolist(),radius=s.radius,
              parts=s.parts,part_columns=['node','mesh','primitive','face_start','face_count','vertex_start','vertex_count'],
              source_K=KBASE.tolist(),source_shape=[RAW,RAW],backgrounds=BACKGROUNDS,lights=LIGHTS.tolist(),views={},pairs=[])
    pairdata={k:[] for k in ('xy','xyz','face','bary','neg')};starts=[0];masks=[];pads=[]
    angles=[0,5,30]+([2,10] if row['split']=='dev' else [])
    with zipfile.ZipFile(tmp,'w',allowZip64=True) as archive:
        def write(key,data,compression=zipfile.ZIP_STORED):
            archive.writestr(zipfile.ZipInfo(key,(2026,1,1,0,0,0)),data,compress_type=compression,compresslevel=1 if compression else None)
        for ei,el in enumerate([15,35]):
            for ai in range(12):
                bi=ei*12+ai;light=(ai+ei)%2; bg=((ai//2)+ei)%2
                views=[]
                for delta in angles:
                    v=make_view(s,model,(30*ai+delta)%360,el,light,bg)
                    name=f'b{bi:02d}_d{delta:02d}';views.append(v)
                    meta['views'][name]=dict(K=v['K'].tolist(),R=v['R'].tolist(),eye=v['eye'].tolist(),crop=v['box'],
                            az=(30*ai+delta)%360,el=el,light=light,bg=bg,mask_index=len(masks))
                    write('rgb/'+name+'.png',png(v['image'])); masks.append(packed(v['mask']));pads.append(packed(v['inside']))
                rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{uid}/{bi}'.encode()).digest()[:8],'little'))
                srcs=[candidates(s,model,v,rng) for v in views]
                for k in range(1,len(angles)):
                    for a,b in [(0,k),(k,0)]:
                        data,qc=edges(s,model,views[a],views[b],srcs[a],rng)
                        p=dict(source=f'b{bi:02d}_d{angles[a]:02d}',target=f'b{bi:02d}_d{angles[b]:02d}',delta=angles[k],**qc)
                        meta['pairs'].append(p);starts.append(starts[-1]+qc['n'])
                        for key,val in data.items():pairdata[key].append(val)
        # Individual .npy members avoid object pickle and enable selective loading.
        arrays={k:np.concatenate(v) for k,v in pairdata.items()}
        arrays.update(offset=np.array(starts,'i'),mask=np.stack(masks),sensor=np.stack(pads))
        for k,a in arrays.items():
            buf=io.BytesIO();np.save(buf,a,allow_pickle=False);write(k+'.npy',buf.getvalue(),zipfile.ZIP_DEFLATED)
        write('meta.json',json.dumps(meta,separators=(',',':')).encode(),zipfile.ZIP_DEFLATED)
    with tmp.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    sizes=np.diff(starts);err=max(r['max_source_reprojection_px'] for r in meta['pairs'])
    if not np.isfinite(err) or err>.02:raise RuntimeError(f'{uid} reprojection error {err}')
    result=dict(uid=uid,split=row['split'],path=str(file),sha256=h,bytes=tmp.stat().st_size,views=len(masks),pairs=len(sizes),
                edges=int(sizes.sum()),empty_pairs=int((sizes==0).sum()),neg_slots=int((arrays['neg']>=0).sum()),max_reprojection_px=err)
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous['sha256']!=h:
            raise RuntimeError(f"Reconstruction differs from retained receipt for {uid}. Kept partial for inspection.")
    tmp.replace(file)
    tmpreceipt=receipt.with_suffix('.tmp');tmpreceipt.write_text(json.dumps(result));tmpreceipt.replace(receipt)
    return result
