"""Exploratory within- versus cross-recording margins on the existing CORe50 development cache."""
from collections import defaultdict
import itertools

import numpy as np
import torch
import yaml

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import eval_smooth_representation_main as ev
from prepare_object_aware_motion import DATA, DEST, OUT
from smooth_representation_pilot import Residual
from summarize_smooth_representation import macro, spread


def margins(z, seqs):
    parts={}
    labels={}
    pos=0
    for s in seqs:
        n=len(s['paths'])
        block=z[pos:pos+n];pos+=n
        split=n//4
        gallery=np.rint(np.linspace(0,split-1,8)).astype(int)
        query=np.rint(np.linspace(n-split,n-1,8)).astype(int)
        obj=s['object_id']
        parts[obj,s['session']]=ev.unit(block[gallery].mean(0)),block[query]
        labels[obj]=s['category']
    assert pos==len(z) and len(labels)==15 and len(parts)==45
    sessions=sorted({s for _,s in parts})
    values=defaultdict(dict)
    for obj,cat in sorted(labels.items()):
        objs=sorted(k for k,v in labels.items() if v==cat)
        own=objs.index(obj)
        for mode in ('within','cross'):
            rows=[]
            for q,g in itertools.product(sessions,repeat=2):
                if (q==g)!=(mode=='within'):continue
                scores=parts[obj,q][1]@np.stack([parts[o,g][0] for o in objs]).T
                margin=scores[:,own]-np.delete(scores,own,axis=1).max(1)
                rows.append([margin.mean(),(margin>0).mean()])
            values[mode][obj]=np.mean(rows,axis=0)
    return values


def main():
    cfg=yaml.safe_load((DATA/'config.lock.yaml').read_text())
    ep=ev.read(OUT/'endpoint.json')['common']
    seq=ev.list_sequences()
    result={}
    for name in ('frozen','patch_base','control','candidate'):
        model=None
        if name!='frozen':
            weights=DEST/name/'model_028.pt' if name=='patch_base' else OUT/name/f'model_{ep:03}.pt'
            model=Residual(cfg).cuda().eval()
            model.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True))
        result[name]=margins(ev.samples('core',model,'cls_patch'),seq)
    summary={}
    for mode in ('within','cross'):
        means={}; intervals={}
        for n,x in result.items():
            arr=np.stack([x[mode][k] for k in sorted(x[mode])])
            means[n]=arr.mean(0)
            if n=='candidate':
                for base in ('frozen','patch_base','control'):
                    other=np.stack([result[base][mode][k] for k in sorted(x[mode])])
                    intervals[base]=[spread(*macro(a,[np.arange(len(a))])) for a in (arr-other).T]
        summary[mode]=dict(means=means,candidate_minus=intervals)
    ev.dump(OUT/'evaluation/session_diagnostic.json',dict(columns=['cosine_margin','top1'],summary=summary,per_object=result,
            role='post hoc development mechanism diagnostic; untouched registered task scores',sessions=sorted({s['session'] for s in seq})))

if __name__=='__main__':main()
