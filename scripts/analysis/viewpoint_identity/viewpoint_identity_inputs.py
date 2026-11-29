"""Locked development enrollment and CPU-only C embeddings for missing references."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torchvision.transforms.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common_direction"))
from common_direction_fit import AN, EV, PREV, OUT as OLD, MAIN, ROOT, FormationEncoder, MEAN, STD, read, sha
from eval_catalog_retrieval import catalog_for, listing_of
from pilot_whole_partial import catalog_canvas, official_crop
from smooth_representation_data import image_for

OUT=AN/'viewpoint_identity_transitions'


def save(name,value):
    path=OUT/name
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


@torch.inference_mode()
def encode(net, rows, load):
    banks=[]
    with ThreadPoolExecutor(6) as pool:
        for j in range(0,len(rows),32):
            x=np.stack(list(pool.map(load,rows[j:j+32])))
            assert x.shape[1:]==(224,224,3)
            x=torch.from_numpy(x).permute(0,3,1,2).float()/255
            with torch.autocast('cpu',torch.bfloat16):
                banks.append(net.encode(normalize(x,MEAN,STD)).numpy())
    return np.concatenate(banks)


def make():
    torch.set_num_threads(8)
    paths=[PREV/'C.pt',OLD/'Control_1024.pt',OLD/'Proposed_1024.pt',EV/'C_abo.npz',EV/'C_retrieval.npz',
           AN/'abo_viewpoint_gap/manifest.json',AN/'spatial_readout/split_manifest.json',
           MAIN/'data/manifest.json',AN/'smooth_representation_v1/object_aware_seed0/motion.json',OUT/'protocol.json']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    assert sha(PREV/'C.pt')==read(PREV/'data_lock.json')['files']['C.pt']
    for p in paths[1:3]:assert sha(p)==read(OLD/'results.json')['checkpoints'][p.name]
    for p in paths[3:5]:assert sha(p)==read(EV/'feature_receipt_baseline.json')[p.name]
    rows=read(paths[5])['rows']
    assert [r['family'] for r in rows]==read(EV/'per_unit.json')['families']
    assert not {r['family'] for r in rows}.intersection(w['family'] for w in read(OLD/'fit_manifest.json'))
    from eval_catalog_retrieval import PROTOCOL
    assert not {r['family'] for r in rows}.intersection(read(PROTOCOL)['protocol']['confirmation_split']['families'])
    item=listing_of({r['spin_id'] for r in rows})
    cats,_=catalog_for({r['family'] for r in rows},item)
    ids=[item[r['spin_id']] for r in rows]
    assert len(set(ids))==len(rows) and set(ids)=={r['item_id'] for r in cats}
    for r,i in zip(rows,ids):r['item']=i
    m=read(paths[8])
    assert sha(paths[7])==m['manifest']
    mr=read(paths[7])['rows']
    byseq=defaultdict(list)
    for role in ('fit','monitor'):
        for i in m[role]['rows']:byseq[mr[i]['family']].append(i)
    categories={s:mr[v[0]]['category'] for s,v in byseq.items()}
    reg=[t for role in ('fit','monitor') for t in m[role]['triples']]
    used={i for t in reg for i in t['indices']}
    ref={};edges={}
    for s,indices in byseq.items():
        if list(categories.values()).count(categories[s])<2:continue
        others=[i for i in indices if i not in used]
        assert len(others)>=2
        ref[s]=[others[0],others[-1]]
        pairs={(a,b):deg for t in reg if t['sequence']==s for a,b,deg in zip(t['indices'][:-1],t['indices'][1:],t['degrees']) if 1<=deg<=5}
        edges[s]=[[a,b,d] for (a,b),d in sorted(pairs.items())]
    sel=sorted({i for seq in ref for i in ref[seq]}|{i for v in edges.values() for a,b,_ in v for i in (a,b)})
    assert not {mr[i]['sha'] for v in ref.values() for i in v}.intersection(mr[i]['sha'] for v in edges.values() for a,b,_ in v for i in (a,b))
    ck=torch.load(PREV/'C.pt',map_location='cpu',weights_only=True)
    assert (ck['arm'],ck['step'])==('C',15360)
    net=FormationEncoder().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    net.load_state_dict(ck['model'])
    catbank=encode(net,cats,lambda r:catalog_canvas(r['path']))
    cobank=encode(net,[mr[i] for i in sel],image_for)
    probe=encode(net,rows,lambda r:official_crop(r['spin_id'],r['slots'][0],r['square']))
    with np.load(EV/'C_abo.npz') as f:existing=f['dev'][np.arange(len(rows)),[r['slots'][0] for r in rows]]
    cos=(existing*probe).sum(1)
    assert cos.min()>.999,cos.min()
    np.savez(OUT/'extra_C.npz',catalog=catbank,co=cobank)
    save('inputs.json',dict(abo=rows,catalog=cats,co_keys=sel,co_ref=ref,co_edges=edges,co_categories=categories,
        co_roles=m['sequences'],registered_triples=len(reg),co_raw_edges=sum(len(t['degrees']) for t in reg),
        cpu_cache_min_cos=float(cos.min()),hashes=hashes,extra_cache_sha=sha(OUT/'extra_C.npz')))


if __name__=='__main__':make()
