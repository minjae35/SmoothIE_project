"""Conditional analysis of the registered ABO gallery's catalog-only connections."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from cache_smooth_representation_dev import AN,DEST,read
from eval_smooth_representation_main import family_flags,dump
from summarize_smooth_representation import D,F,macro,spread

def main():
    assert (DEST/'development_decision.json').exists()
    old=np.load(AN/'abo2000_multiview_diagnosis/features.npz')
    refs=old['fit_labels'];labels=old['dev_labels']
    evidence=read(DEST/'gallery_independence.json')
    out={}
    for key in ('reviewed','original_conservative'):
        removed=evidence['graphs'][key]['connected_reference_families']
        keep=~np.isin(old['fit_ids'],removed);supported=np.isin(labels,refs[keep]);runs={}
        for only_supported in [False,True]:
            mask=supported if only_supported else np.ones(len(labels),bool)
            truth=labels[mask];groups=[np.flatnonzero(truth==c) for c in np.unique(truth)]
            ss={}
            for name in (D,F,'frozen','proposed','control2000','candidate2000'):
                with np.load(DEST/'evaluation'/(name+'_reference.npz')) as f:
                    flags=family_flags(truth,refs[keep],f['means'][keep],f['q'][mask])
                ss[name]={m:macro(v,groups) for m,v in flags.items()}
            deltas={}
            for metric in ('category','nearest'):
                a,ad=ss[D][metric]
                deltas[metric]={}
                for other in (F,'frozen','proposed'):
                    b,bd=ss[other][metric]
                    deltas[metric][other]=spread(a-b,ad-bd)
            runs['supported_only' if only_supported else 'all_queries']=dict(objects=int(mask.sum()),categories=len(groups),
                means={a:{k:v[0] for k,v in q.items()} for a,q in ss.items()},D_minus=deltas)
        out[key]=dict(gallery_objects=int(keep.sum()),retained_gallery_classes=len(np.unique(refs[keep])),
            no_reference_classes=sorted(set(labels[~supported])),comparisons=runs)
    dump(DEST/'gallery_sensitivity.json',out)
if __name__=='__main__':main()
