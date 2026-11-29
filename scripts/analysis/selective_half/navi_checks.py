"""Original NAVI capture-cluster sensitivity and six-comparison Holm family at scale 0.5."""
import numpy as np
from diagnostic import *
def main():
    cfg=read(OUT/'navi/protocol.json')
    ids=cfg['objects'];ng=cfg['cohorts']
    groups=[np.array([ids.index(o) for o in g]) for g in ng]
    ix=np.random.default_rng(0).integers(len(groups),size=(10000,len(groups)))
    signs=np.random.default_rng(0).choice([-1.,1.],(100000,len(ids)))
    sizes=np.array([len(g) for g in groups])
    ob={name:read(OUT/'navi'/name/'metrics.json')['object_values'] for name in cfg['weights']}
    names=('aligned','pck','rotation_failure_penalized');results={}
    for tag in ['0','1','2','average']:
        seeds=range(3) if tag=='average' else [int(tag)]
        tests=[];rr={}
        for ref in ('control','global'):
            rr[ref]={}
            for k in names:
                v=np.mean([[ob[f'local_{s}'][k][o]-ob[f'{ref}_{s}'][k][o] for o in ids] for s in seeds],axis=0)
                p=float((1+np.count_nonzero(abs(signs@v/len(ids))>=abs(v.mean())-1e-15))/(1+len(signs)))
                sums=np.array([v[g].sum() for g in groups])
                rr[ref][k]=dict(diff=v.mean(),p=p,capture_ci95=np.quantile(sums[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist())
                tests.append((p,ref,k))
        bound=0
        for i,(p,ref,k) in enumerate(sorted(tests)):
            bound=max(bound,min(1,p*(len(tests)-i)));rr[ref][k]['holm_p']=bound
        results[tag]=rr
    write(OUT/'navi/paired_sensitivity.json',results)
if __name__=='__main__':main()
