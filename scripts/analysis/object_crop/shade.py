"""Opaque glTF material shading under two fixed directional illuminants."""
import numpy as np
from gltf_scene import unit

def srgb(c):
    return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def display(c):
    c=np.maximum(c,0)
    return np.uint8(np.clip(np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055),0,1)*255+.5)

def tex(scene,spec,uv):
    t=scene.doc['textures'][spec['index']]; im=scene.images[t['source']]
    sampler=scene.doc.get('samplers',[])[t['sampler']] if 'sampler' in t else {}
    def at(i,n,wrap):
        if wrap==33071:return np.clip(i,0,n-1)
        if wrap==33648:
            a=i%(2*n);return np.minimum(a,2*n-1-a)
        return i%n
    h,w=im.shape[:2]; u=uv[:,0]*w-.5;v=uv[:,1]*h-.5
    x=np.floor(u).astype(int);y=np.floor(v).astype(int)
    wx=sampler.get('wrapS',10497);wy=sampler.get('wrapT',10497)
    if sampler.get('magFilter')==9728:
        return im[at(np.floor(v+.5).astype(int),h,wy),at(np.floor(u+.5).astype(int),w,wx)].astype('f')/255
    dx=(u-x).astype('f')[:,None];dy=(v-y).astype('f')[:,None]
    x0,x1=at(x,w,wx),at(x+1,w,wx);y0,y1=at(y,h,wy),at(y+1,h,wy)
    return ((im[y0,x0]*(1-dx)+im[y0,x1]*dx)*(1-dy)+(im[y1,x0]*(1-dx)+im[y1,x1]*dx)*dy)/255

def shade(scene,ids,weights,view,light):
    faces=scene.faces[ids]; mids=scene.mat[ids]
    def interp(a):return np.einsum('ijk,ij->ik',a[faces],weights)
    UV=interp(scene.uv); N=interp(scene.n); V=unit(view); color=interp(scene.color)
    e1=scene.v[faces[:,1]]-scene.v[faces[:,0]];e2=scene.v[faces[:,2]]-scene.v[faces[:,0]]
    fallback=np.linalg.norm(N,axis=1)<1e-7; N[fallback]=np.cross(e1[fallback],e2[fallback]); N=unit(N)
    N*=np.where(np.sum(N*V,axis=1,keepdims=True)<0,-1,1)
    out=np.zeros_like(N);normal=N.copy()
    for mi in np.unique(mids):
        ix=np.flatnonzero(mids==mi);m=scene.materials[mi];p=m.get('pbrMetallicRoughness',{})
        uv=UV[ix];base=color[ix]*np.asarray(p.get('baseColorFactor',[1]*4)[:3],dtype='f')
        if 'baseColorTexture' in p:base*=srgb(tex(scene,p['baseColorTexture'],uv))
        if 'KHR_materials_unlit' in m.get('extensions',{}):
            out[ix]=base;continue
        n=N[ix];v=V[ix];h=unit(v+light)
        if 'normalTexture' in m:
            rel=scene.uv[faces[ix]]-scene.uv[faces[ix,0]][:,None,:]
            dx,dy=rel[:,1],rel[:,2]
            det=dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0];ok=np.abs(det)>1e-8
            tan=(e1[ix]*dy[:,1,None]-e2[ix]*dx[:,1,None])/np.where(ok,det,1)[:,None]
            tan=unit(tan-n*np.sum(n*tan,axis=1,keepdims=True)); bitan=np.cross(n,tan)*np.sign(det)[:,None]
            tangent=tex(scene,m['normalTexture'],uv)*2-1;tangent[:,:2]*=m['normalTexture'].get('scale',1)
            mapped=unit(tan*tangent[:,0,None]+bitan*tangent[:,1,None]+n*tangent[:,2,None])
            n=np.where(ok[:,None],mapped,n)
        normal[ix]=n
        metal=np.full((len(ix),1),p.get('metallicFactor',1.),'f')
        rough=np.full_like(metal,p.get('roughnessFactor',1.))
        if 'metallicRoughnessTexture' in p:
            mr=tex(scene,p['metallicRoughnessTexture'],uv);metal*=mr[:,2,None];rough*=mr[:,1,None]
        def dot(a,b):return np.maximum(np.sum(a*b,axis=1,keepdims=True),.0001)
        nl=dot(n,light);nv=dot(n,v);nh=dot(n,h);vh=dot(v,h)
        a2=np.maximum(rough,.08)**4
        D=a2/(np.pi*((nh**2*(a2-1)+1)**2)+1e-8)
        k=(rough+1)**2/8;G=nl/(nl*(1-k)+k)*nv/(nv*(1-k)+k)
        f0=.04*(1-metal)+metal*base;F=f0+(1-f0)*(1-np.minimum(vh,1))**5
        ao=1
        if 'occlusionTexture' in m:
            oc=m['occlusionTexture'];ao=1-oc.get('strength',1)*(1-tex(scene,oc,uv)[:,0,None])
        em=np.array(m.get('emissiveFactor',[0]*3),'f')
        if 'emissiveTexture' in m:em=em*srgb(tex(scene,m['emissiveTexture'],uv))
        out[ix]=.38*base*ao+nl*(.86*(1-F)*(1-metal)*base+.22*D*G*F/(4*nv*nl))+em
    return display(out),normal
