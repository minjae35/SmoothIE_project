"""Retrospective ABO development readout. No fitting, official data, or external cohort."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "abo_information_audit"
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from pilot_whole_partial import official_crop
from cache_anchor_motion import choose_families, family_rows
from eval_instance_aware_retrieval import load_student
from train_instance_aware import FourBlockStudent, encode_chunks

def read(path):
    return json.loads(path.read_text())

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows=family_rows(choose_families()['internal_dev'])
    assert len(rows)==64
    passed={r['spin_id']:set(map(int,r['passed'])) for r in read(ROOT/'outputs/smoothie_train/pair_catalog.json')['spins']}
    items=[]
    used=[]
    for r in rows:
        s=r['spin_id']
        gallery=[i for i in range(0,72,6) if i in passed[s]]
        query=[i for i in range(0,72,2) if i%6 and i in passed[s] and
               i-i%6 in gallery and (i-i%6+6)%72 in gallery]
        if not query:continue
        start=len(items)
        items.extend((s,i,r['square']) for i in gallery+query)
        used.append((r['family'],start,gallery,query))
    assert len(used)>0
    with ThreadPoolExecutor(10) as p:
        images=np.stack(list(p.map(lambda x:official_crop(*x),items)))
    device=torch.device('cuda:0')
    results={}
    an=OUT.parent
    roles={'frozen':None,'proposed':an/'smooth_distill/proposed.pt'}
    for step,dirname in [(100,'intermediate_preservation'),(250,'abo_only_2000'),(2000,'abo_only_2000')]:
        for role in ('control','candidate'):
            roles[f'{role}_{step}']=an/dirname/(f'{role}_step0250.pt' if step==250 else f'{role}_step{step}.pt')
    for name,path in roles.items():
        if path is None:
            model=FourBlockStudent().to(device).eval().requires_grad_(False)
        else:
            model=load_student(path,device,name!='proposed')
            if name!='proposed':
                assert torch.load(path,map_location='cpu',weights_only=False)['step']==int(name.split('_')[1])
        with torch.inference_mode():
            feats=encode_chunks(model,images,device,False).cpu().double().numpy()
        del model
        assert np.allclose(np.linalg.norm(feats,axis=1),1,atol=1e-5)
        by={}
        for fam,start,g,q in used:
            ref=feats[start:start+len(g)]
            qry=feats[start+len(g):start+len(g)+len(q)]
            nearest=np.asarray(g)[(qry@ref.T).argmax(axis=1)]
            dist=np.abs(nearest-np.asarray(q))
            error=5*np.minimum(dist,72-dist)
            assert error.min()>=10
            by[fam]=float(error.mean())
        results[name]=by
    rng=np.random.default_rng(0)
    draws=rng.integers(len(used),size=(10000,len(used)))
    def diff(a,b):
        delta=np.array(list(results[a].values()))-np.array(list(results[b].values()))
        return dict(delta_deg=delta.mean(),ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
    payload=dict(scope='retrospective development on original 64-family list. Single-spin same-object labeled reference. Passed views only. Gallery every 30 degrees; query at +10 and +20 if both bracketing gallery views available, 10 degree minimum possible. Ties by smallest gallery azimuth. Family-equal mean circular error in degrees; resample families together for comparisons. No fitted probe.', family_count=len(used),gallery_views=sum(len(g) for _,_,g,_ in used),query_views=sum(len(q) for _,_,_,q in used),classifications={name:float(np.mean(list(by.values()))) for name,by in results.items()},contrasts={k+'_minus_frozen':diff(k,'frozen') for k in results if k!='frozen'},candidate_minus_control={str(k):diff(f'candidate_{k}',f'control_{k}') for k in [100,250,2000]},errors_by_family=results)
    with (OUT/'viewpoint.json').open('x') as f:json.dump(payload,f,indent=2,allow_nan=False)
    print({k:v for k,v in payload.items() if k!='errors_by_family'})
if __name__=='__main__':
    main()
