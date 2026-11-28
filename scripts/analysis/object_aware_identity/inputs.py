"""Deterministic cross-observation positives and paired RGB interventions."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import sys
from time import monotonic
_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_ROOT / 'src'), str(_ROOT / 'scripts'), str(_ROOT / 'scripts/analysis'), str(_ROOT / 'scripts/analysis/factorized_cross_reconstruction')]
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm
from fit import ROOT, DATA, MAIN, AN, OUT as OLD, read, write, digest
from pilot_whole_partial import fixed_crop, frame_path
from smoothie.data.co3d_pairs import natural_plate
from smoothie.models.frozen import FrozenEncoder

DEST = AN/'object_aware_identity_pair'
MOTION = MAIN.parent/'object_aware_seed0/motion.json'
META = AN/'viewpoint_identity_transitions/inputs.json'
SOURCE = MAIN/'schedule_001.json.gz'
COHORT = AN/'catalog_ma5_train/train_manifest.json'


def bank_design():
    DEST.mkdir(exist_ok=False)
    rows=read(DATA/'manifest.json')['rows']
    motion=read(MOTION)
    assert motion['manifest']==digest(DATA/'manifest.json')
    meta=read(META)
    lock=dict(seed=0,steps=1000,arms=['Control','Proposed'],cap_seconds=3600,
              inputs={str(p.relative_to(ROOT)):digest(p) for p in (DATA/'manifest.json', META, MOTION, SOURCE, COHORT, OLD/'catalog.npy',OLD/'protocol.json',OLD/'exposure.json',AN/'instance_aware/reference_caps.json')},
              schedule='64 distinct reviewed groups: 32 spin/catalog and 32 spin/composite (+90 degrees); four signed framing templates crossed with recurring donor scenes. Same draws, initialization, optimizer, loss weights 1; only Proposed adds legacy seven-term ABO A+B.',
              preservation='Self-reconstruction of both positive endpoints plus structural hinge, teacher-neighbor KL and point fidelity on clean features in rotated basis. 64 spin +32 catalog +32 verified CO3D diversity rows.',
              gradient='Pre-update at 1,250,500,750,1000. Shared encoder only. Compare smoothness with preservation (including reconstruction) and with identity separately. No feedback into training.',
              decision='Previous final 768 geometry, structural/functional noninferiority and core object utility vs Frozen AND new Control, including Holm and onset rule, no task harm. Factor separation is not a gate. Secondary guard: simultaneous -1pp one-sided NI vs Frozen for changed-background product top1 and background donor decoding (other-product nearest centroid). All paired object draws. Three fixed monitor plates equally weighted. Paired white uses identical extracted foreground/framing. No official test.')
    write('protocol.json',lock,DEST)
    split=read(ROOT/'outputs/abo_prep/split.json')['groups']
    listing={s:g['listing_ids'] for g in split if g['split']=='train' for s in g['spin_ids']}
    ref={(r['spin_id'],r['image_id']):r['item_id'] for r in read(COHORT)['train_rows']}
    spin=defaultdict(dict); catalog=defaultdict(list)
    for i,r in enumerate(rows):
        if r['role']!='fit': continue
        if r['source']=='spin': spin[r['spin']][r['az']]=i
        if r['source']=='catalog' and listing[r['spin']]==[ref[r['spin'],r['image_id']]]:
            catalog[r['spin']].append(i)
    rng=np.random.default_rng(0); syn=[]; natural=defaultdict(list)
    donor_ids={}
    for role in ('fit','monitor'):
        seq=defaultdict(list)
        for i in motion[role]['rows']: seq[rows[i]['family']].append(i)
        donor_ids[role]=[v[len(v)//2] for _,v in sorted(seq.items())]
    assert [len(v) for v in donor_ids.values()]==[24,3]
    train_sha={r['sha'] for r in rows if r['role']=='fit' and r['source'] in ('catalog','spin')}
    fit_fam={r['family'] for r in rows if r['role']=='fit' and r['source'] in ('catalog','spin')}
    fit_list={j for s in set(spin)|set(catalog) for j in listing[s]}
    assert all(r['family'] not in fit_fam and r['item'] not in fit_list for r in meta['abo'])
    assert all(digest(Path(g['path'])) not in train_sha for g in meta['catalog'])
    assert not set(rows[i]['family'] for i in motion['fit']['rows']) & set(rows[i]['family'] for i in motion['monitor']['rows'])
    assert not set(rows[i]['sha'] for i in motion['fit']['rows']) & set(rows[i]['sha'] for i in motion['monitor']['rows'])
    assert all(not e['overlap'] for e in read(OLD/'exposure.json')['enrolled'].values())
    for n,s in enumerate(sorted(set(spin)&set(catalog))):
        views=spin[s]; candidates=[a for a in sorted(views) if (a+18)%72 in views]
        if not candidates: continue
        grp=rows[next(iter(views.values()))]['group']
        natural[grp].append([list(views.values()),catalog[s]])
        for j,a in enumerate(rng.choice(candidates,4,replace=False).tolist()):
            for style in range(4):
                donor=(n+j*5+style*7)%24
                syn.append([views[a],views[(a+18)%72],style,donor,grp])
    assert len(syn)==9184 and len(natural)==525
    cats=Counter(r['category'] for r in meta['abo'])
    evalrows=[]
    for i,r in enumerate(meta['abo']):
        if cats[r['category']]<2: continue
        for slot in r['slots']:
            assert digest(frame_path(r['spin_id'],slot)) not in train_sha
            evalrows.append([i,slot])
    assert len(set(i for i,_ in evalrows))==55
    data=dict(synthetic=syn,natural=natural,donor_ids=donor_ids,evalrows=evalrows)
    write('manifest.json',data,DEST)
    return data,rows,meta


def plate(row):
    p=Path(row['path'])
    mask=p.parent.parent/'masks'/(p.stem+'.png')
    with Image.open(p) as im, Image.open(mask) as m:
        raw=natural_plate(np.array(im.convert('RGB')),np.array(m))
    return Image.fromarray(raw).resize((224,224),Image.Resampling.BICUBIC)


def render(path,square,backgrounds,scale,dx):
    whole,mask,_=fixed_crop(path,square)
    ys,xs=np.where(mask)
    box=(int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1))
    obj=whole.crop(box)
    alpha=Image.fromarray((mask*255).astype('uint8')).crop(box)
    size=tuple(max(1,round(k*scale)) for k in obj.size)
    obj=obj.resize(size,Image.Resampling.BICUBIC); alpha=alpha.resize(size,Image.Resampling.BILINEAR)
    x=int(np.clip(round((box[0]+box[2]-size[0])/2+dx),0,224-size[0]))
    y=int(np.clip(round((box[1]+box[3]-size[1])/2),0,224-size[1]))
    out=[]
    for bg in backgrounds:
        img=bg.copy(); img.paste(obj,(x,y),alpha); out.append(np.asarray(img))
    return out


def encode():
    data,rows,meta=bank_design()
    plates={k:[plate(rows[i]) for i in v] for k,v in data['donor_ids'].items()}
    white=Image.new('RGB',(224,224),'white')
    def fit_one(j):
        _,view,style,donor,_=data['synthetic'][j]; r=rows[view]
        return render(Path(r['path']),r['square'],[plates['fit'][donor]],(.8,1.)[style//2],(-18,18)[style%2])
    def dev_one(j):
        i,a=data['evalrows'][j]; r=meta['abo'][i]
        return render(frame_path(r['spin_id'],a),r['square'],[white,*plates['monitor']],1.,0)
    t=monotonic(); encoder=FrozenEncoder('dinov2_vitb14','cuda:0')
    with ThreadPoolExecutor(8) as pool:
        for key,items,fn,num in [('synthetic',data['synthetic'],fit_one,1),('eval',data['evalrows'],dev_one,4)]:
            cache=np.lib.format.open_memmap(DEST/(key+'.npy'),mode='w+',dtype='float32',shape=(len(items),num,768))
            chunk=64//num
            for j in tqdm(range(0,len(items),chunk),desc=key,mininterval=10):
                pixels=np.stack([im for group in pool.map(fn,range(j,min(j+chunk,len(items)))) for im in group])
                cls=encoder.encode(torch.from_numpy(pixels).permute(0,3,1,2))
                cache[j:j+chunk]=F.normalize(cls).numpy().reshape(-1,num,768)
            cache.flush()
    torch.cuda.synchronize()
    write('cache_receipt.json',dict(seconds=monotonic()-t,sha={n:digest(DEST/n) for n in ['synthetic.npy','eval.npy','manifest.json','protocol.json']}),DEST)


if __name__=='__main__':
    torch.set_num_threads(2)
    encode()
