"""Export maximum-matching coordinates using the archived NAVI scoring geometry."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from common import N
P=14

def direction(src,tgt,return_points=False):
    z,mask,safe,k,r,t=src
    z2,mask2,safe2,k2,r2,t2=tgt
    yy,xx=np.mgrid[2:N:4,2:N:4]
    pick=mask[yy,xx]
    x,y=xx[pick],yy[pick]
    if not len(x):
        return (0,0.,0,np.empty((0,4),'f')) if return_points else (0,0.,0)
    uv=np.column_stack((x+.5,y+.5))
    def unproject(points,depth,intr):
        return np.column_stack(((points-intr[2:])/intr[:2],np.ones(len(depth))))*depth[:,None]
    def project(points,intr):
        return points[:,:2]/np.maximum(points[:,2:],1e-8)*intr[:2]+intr[2:]
    pts=unproject(uv,z[y,x],k)
    target=((pts-t)@r)@r2.T+t2
    v=project(target,k2)
    valid=(target[:,2]>0)&((v>=0)&(v<N)).all(axis=1)
    ix,iy=np.floor(v).astype(np.int64).clip(0,N-1).T
    observed=z2[iy,ix]
    valid &= mask2[iy,ix] & (np.abs(target[:,2]-observed)<=.01*np.maximum(observed,1e-8))
    pts2=unproject(np.column_stack((ix+.5,iy+.5)),observed,k2)
    back=((pts2-t2)@r2)@r.T+t
    valid &= (back[:,2]>0)&(np.linalg.norm(project(back,k)-uv,axis=1)<=1.5)
    overlap=float(valid.mean())
    valid &= safe[y,x]&safe2[iy,ix]
    # Each accepted point must occupy a distinct patch on both images.
    source_ids=(y//P)*(N//P)+x//P
    target_ids=(iy//P)*(N//P)+ix//P
    ia,ib=source_ids[valid],target_ids[valid]
    graph=csr_matrix((np.ones(len(ia),np.int32),(ia,ib)),shape=((N//P)**2,(N//P)**2))
    matches=maximum_bipartite_matching(graph,perm_type="column")
    result=int((matches>=0).sum()),overlap,len(x)
    if return_points:
        selected=np.flatnonzero(valid & (matches[source_ids]==target_ids))
        _,first=np.unique(source_ids[selected],return_index=True)
        selected=selected[first]
        coords=np.column_stack([uv[selected],v[selected]]).astype('f')
        if len(coords)!=result[0]:raise ValueError("Matching cardinality mismatch")
        return (*result,coords)
    return result

