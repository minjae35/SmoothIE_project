"""Score the fixed annotation rule and stored stable-state triplets with frozen ABO models."""
from extract import OUT, ROOT, tile, dump, Image, ImageDraw
from baseline import load_baseline
from pathlib import Path
import json
import random
import csv
import numpy as np

def read_events():
    return json.loads((OUT/'events.json').read_text())

def samples():
    events=read_events()
    old,cache=load_baseline()
    images={}
    rows=[]
    for e in events:
        ids=[]
        for cam,key in [(0,'post'),(1,'post'),(1,'pre'),(0,'pre')]:
            image_id=f"{e['rec']}/{cam}/{e['frames'][key]}"
            if image_id not in images:
                images[image_id]=np.asarray(tile(e,cam,key)).copy()
            ids.append(image_id)
        rows.append(dict(id=e['id'],rec=e['rec'],source='annotation',cam_a=0,cam_pn=1,
                         a=ids[0],p=ids[1],n=ids[2],pre_other=ids[3]))
    for r in old:
        ids=[]
        for slot in r['frames']:
            k=f'cache/{slot}'
            images[k]=cache[slot]
            ids.append(k)
        rows.append(dict(id=r['id'],rec=r['rec'],source='stable',cam_a=r['anchor'],cam_pn=r['other'],a=ids[0],p=ids[1],n=ids[2]))
    return rows,images

def blind_sheets(rows,images):
    part=[r for r in rows if (r['cam_a'],r['cam_pn'])==(0,1)]
    random.Random(2731).shuffle(part)
    folder=OUT/'blind';folder.mkdir(exist_ok=True)
    dump('blind_key.json',{str(i+1):r['id'] for i,r in enumerate(part)})
    for first in range(0,len(part),6):
        page=Image.new('RGB',(6*224,3*250),'white')
        d=ImageDraw.Draw(page)
        for j,r in enumerate(part[first:first+6]):
            x=(j%2)*672;y=(j//2)*250
            d.text((x+4,y+4),f"#{first+j+1}     Anchor                  Positive                 Negative",fill='black')
            for k,t in enumerate(['a','p','n']):
                page.paste(Image.fromarray(images[r[t]]),(x+k*224,y+22))
        page.save(folder/f'{first//6+1:02}.jpg',quality=93)

def score(rows,images):
    import torch
    from eval_instance_aware_retrieval import load_student
    from train_instance_aware import encode_chunks
    paths=list(images)
    device=torch.device('cuda:0')
    for role in ['control','candidate']:
        ckpt=OUT.parent/'abo_only_2000'/f'{role}_step2000.pt'
        model=load_student(ckpt,device,True)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        bank={}
        with torch.inference_mode():
            for start in range(0,len(paths),32):
                keys=paths[start:start+32]
                zs=encode_chunks(model,np.stack([images[k] for k in keys]),device,False).float().cpu().numpy()
                assert np.allclose(np.linalg.norm(zs,axis=1),1,atol=1e-5)
                bank.update(zip(keys,zs))
        for r in rows:
            a,p,n=(bank[r[k]] for k in ['a','p','n'])
            dap=1-float(a@p);dan=1-float(a@n)
            r[role+'_dap']=dap;r[role+'_dan']=dan
            r[role+'_gap']=dan-dap
            if 'pre_other' in r:
                a0=bank[r['pre_other']]
                r[role+'_reverse_time_gap']=float(a0@n-a0@p)
        del model
    dump('frozen_scores.json',rows)

if __name__=='__main__':
    import sys
    rows,images=samples()
    if 'blind' in sys.argv:
        blind_sheets(rows,images)
    if 'score' in sys.argv:
        score(rows,images)
