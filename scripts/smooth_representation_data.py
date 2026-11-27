"""Train-only manifests and feature banks for the smooth representation pilot."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from pilot_catalog_ma5_train import family_key, load_items
from pilot_whole_partial import catalog_canvas, frame_path, official_crop
from train_instance_aware import FourBlockStudent, encode_chunks
from eval_instance_aware_retrieval import load_student
from smoothie.data.transforms import geometry, POLICY_PAD_SQUARE
from smoothie.models.smoothie import normalize_uint8
from cache_anchor_motion import PROPOSED_SHA, sha256

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / 'outputs/smoothie_analysis'
CO = Path('/workspace/datasets/CO3Dv2_single_sequence')
OUT = AN / 'smooth_representation_v1/pilot_seed0_v1_1'


def read(path):
    return json.loads(Path(path).read_text())


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.pending')
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    os.replace(tmp, path)


class Components:
    def __init__(self):
        self.parent = {}

    def root(self, key):
        self.parent.setdefault(key, key)
        while key != self.parent[key]:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def link(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[max(a,b)] = min(a,b)


def monitor_keys(groups, fraction):
    selected = set()
    for category, units in sorted(groups.items()):
        order = sorted(set(units), key=lambda k: hashlib.sha256(('0|' + k).encode()).digest())
        selected.update(order[:min(len(order)-1, round(len(order)*fraction))])
    return selected


def prepare(cfg, reviewed_secondary=None):
    if (OUT/'manifest.json').exists():
        raise FileExistsError('Manifest exists; use the recorded run.')
    if reviewed_secondary is not None:
        from smooth_representation_groups import image_key
    pairs = read(ROOT/cfg['data']['abo_source'])['spins']
    split = read(ROOT/cfg['data']['abo_group_split'])['groups']
    items = load_items()
    graph = Components()
    blocked = set()
    old = read(AN/'masked_center/manifest.json')
    spatial = read(AN/'spatial_readout/split_manifest.json')
    reserved = set(old['holdout_families']) | set(read(AN/'whole_partial/manifest.json')['internal_holdout_families'])
    reserved.update(r['family'] for r in spatial['hold_rows'])
    family, category = {}, {}
    for group in split:
        for spin in group['spin_ids']:
            node = 's:'+spin
            keys = set()
            for listing in group['listing_ids']:
                graph.link(node,'l:'+listing)
                if listing not in items:
                    blocked.add(node)
                    continue
                info = items[listing]
                fam = family_key(info, spin)
                keys.add(fam)
                graph.link(node,'f:'+fam)
                if reviewed_secondary is not None and not fam.startswith('singleton:'):
                    graph.link(node,'model:'+fam.rsplit('|',1)[0])
                for image_id in info['images']:
                    graph.link(node, 'i:'+image_id if reviewed_secondary is None else image_key(image_id, group['product_type'], reviewed_secondary))
            if group['split'] != 'train' or group['quarantine'] or len(keys)!=1 or keys & reserved:
                blocked.add(node)
            if keys:
                family[spin] = sorted(keys)[0]
            category[spin] = group['product_type']
    all_rows = []
    windows = []
    for spinrow in pairs:
        spin = spinrow['spin_id']
        for az in sorted(spinrow['passed']):
            all_rows.append(dict(source='spin', spin=spin, az=az, path=str(frame_path(spin, az)),
                                 family=family.get(spin,''), category=category[spin], square=spinrow['square']))
    for r in read(AN/'catalog_ma5_train/train_manifest.json')['train_rows']:
        all_rows.append(dict(source='catalog',spin=r['spin_id'],family=r['family'],category=category[r['spin_id']],
                             path=r['path'], image_id=r['image_id']))
    sequences=read(CO/'smoothie_sequence_split.json')['sequences']
    wanted=defaultdict(set)
    for r in sequences:
        if r['split']=='train':
            wanted[r['category']].add(r['sequence_name'])
    assert sum(map(len,wanted.values()))==68
    for cat,names in sorted(wanted.items()):
        with gzip.open(CO/cat/'frame_annotations.jgz','rt') as handle:
            for r in json.load(handle):
                seq=r['sequence_name']
                if seq in names and (r.get('mask') or {}).get('mass') not in (None,0,1_000_000):
                    path=CO/r['image']['path']
                    all_rows.append(dict(source='co3d',family='co:'+cat+'/'+seq,category=cat,path=str(path)))
    def digest(r):
        return hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()
    with ThreadPoolExecutor(12) as pool:
        for r,d in zip(all_rows,pool.map(digest,all_rows)):
            r['sha']=d
            key='s:'+r['spin'] if 'spin' in r else r['family']
            graph.link(key,'hash:'+d)
    excluded={graph.root(k) for k in blocked}
    eligible=[r for r in all_rows if graph.root('hash:'+r['sha']) not in excluded]
    categories=defaultdict(list)
    for r in eligible:
        r['group']=graph.root('hash:'+r['sha'])
        categories[r['group']].append(('co3d' if r['source']=='co3d' else 'abo',r['category']))
    strata=defaultdict(set)
    for g,values in categories.items():
        strata[Counter(values).most_common(1)[0][0]].add(g)
    # CO3D usually has just one sequence/category: stratify by source when
    # per-category rounding leaves the entire monitor empty.
    fraction=cfg['data']['monitor_fraction_by_group']
    monitor=monitor_keys(strata,fraction)
    co_groups={g for g,v in categories.items() if v[0][0]=='co3d'}
    if not monitor & co_groups:
        monitor.update(monitor_keys({'co3d':co_groups},fraction))
    rows=[]; seen=set(); lookup={}
    counts=Counter()
    for r in eligible:
        if reviewed_secondary and r.get('image_id') in reviewed_secondary:
            continue
        role='monitor' if r['group'] in monitor else 'fit'
        if r['source']!='spin' and r['sha'] in seen:
            continue
        seen.add(r['sha'])
        r['role']=role
        if r['source']=='spin':
            lookup[r['spin'],r['az']]=len(rows)
        rows.append(r)
        counts[role+'_'+r['source']]+=1
    for r in pairs:
        s=r['spin_id']; edges=set(map(tuple,r['near']))
        for k in range(72):
            slots=[(k+i)%72 for i in (-2,-1,0,1,2)]
            if not all((s,a) in lookup for a in slots) or not all(e in edges for e in zip(slots,slots[1:])):
                continue
            far=[lookup[s,a] for a in ((k+18)%72,(k-18)%72) if (s,a) in lookup]
            windows.append(dict(slots=[lookup[s,a] for a in slots],far=far,id=f'{s}_{k}'))
    role_hashes=[{r['sha'] for r in rows if r['role']==role} for role in ('fit','monitor')]
    assert not role_hashes[0]&role_hashes[1]
    raw_total=sum(len(r['passed']) for r in pairs)
    assert raw_total==120587
    summary=dict(counts=counts, abo_total=raw_total,excluded_spin=raw_total-counts['fit_spin']-counts['monitor_spin'],
                 groups={role:len({r['group'] for r in rows if r['role']==role}) for role in ('fit','monitor')},
                 windows=dict(Counter(rows[w['slots'][0]]['role'] for w in windows)),
                 config_sha=sha256(OUT/'config.lock.yaml'))
    save('manifest.json',dict(rows=rows,windows=windows,summary=summary,
          excluded=[(r.get('spin'), r.get('az'),r['sha'],'protected_or_ambiguous_component') for r in all_rows if r['source']=='spin' and 'group' not in r]))
    print(summary,flush=True)


def image_for(r):
    if r['source']=='spin':
        return official_crop(r['spin'],r['az'],r['square'])
    if r['source']=='catalog':
        return catalog_canvas(r['path'])
    with Image.open(r['path']) as im:
        return np.asarray(geometry(im,POLICY_PAD_SQUARE))


@torch.inference_mode()
def cache(cfg, shard, shards, prior=None):
    rows=read(OUT/'manifest.json')['rows']
    ids=np.array_split(np.arange(len(rows)),shards)[shard]
    folder=OUT/f'cache_{shard}'
    folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():
        return
    device=torch.device('cuda:'+str(shard))
    torch.cuda.set_device(device)
    start=time.monotonic()
    backbone=FourBlockStudent().to(device).eval().requires_grad_(False).backbone
    teacher_path=AN/'smooth_distill/proposed.pt'
    assert sha256(teacher_path)==PROPOSED_SHA
    teacher=load_student(teacher_path,device,False)
    assert not any(p.requires_grad for p in backbone.parameters())
    tokens=np.lib.format.open_memmap(folder/'tokens.npy',mode='w+',dtype='float16',shape=(len(ids),5,768))
    prop=np.lib.format.open_memmap(folder/'proposed.npy',mode='w+',dtype='float16',shape=(len(ids),768))
    # Recover available per-view teacher rows from the previous fit cache.
    with np.load(AN/'frozen_invertible_pilot/fit_features.npz') as z:
        keys=list(zip(z['spins'].tolist(),z['az'].tolist()))
        stored=dict(zip((keys[i] for i in z['teacher_indices']),z['teacher']))
    old_rows={}
    if prior:
        previous=read(prior/'manifest.json')['rows']
        def key(r):
            return (r['source'],r['sha'],tuple(r.get('square',())))
        for p in sorted(prior.glob('cache_*/done.json')):
            rec=read(p); folder_old=p.parent
            assert rec['tokens_sha']==sha256(folder_old/'tokens.npy') and rec['proposed_sha']==sha256(folder_old/'proposed.npy')
            old_t=np.load(folder_old/'tokens.npy',mmap_mode='r'); old_p=np.load(folder_old/'proposed.npy',mmap_mode='r')
            for j,r in enumerate(previous[rec['first']:rec['end']]):
                old_rows[key(r)]=(old_t,old_p,j)
    reused=0
    missing_ids=[]
    for j,absolute in enumerate(ids):
        hit=old_rows.get(key(rows[int(absolute)])) if prior else None
        if hit:
            t,p,k=hit;tokens[j]=t[k];prop[j]=p[k];reused+=1
        else:missing_ids.append(j)
    hits=0; worst=1.
    with ThreadPoolExecutor(12) as executor:
        for offset in range(0,len(missing_ids),96):
            ix=np.array(missing_ids[offset:offset+96])
            chunk=[rows[int(k)] for k in ids[ix]]
            images=np.stack(list(executor.map(image_for,chunk)))
            x=normalize_uint8(torch.from_numpy(images).permute(0,3,1,2),device)
            features=backbone.forward_features(x)
            patch=features['x_norm_patchtokens'].float().reshape(-1,2,8,2,8,768).mean((2,4)).reshape(-1,4,768)
            full=F.normalize(torch.cat([features['x_norm_clstoken'].float()[:,None],patch],dim=1),dim=-1)
            tokens[ix]=full.cpu().numpy()
            back=torch.tensor(np.array(tokens[ix]),device=device,dtype=torch.float32)
            worst=min(worst,float(F.cosine_similarity(full,back,dim=-1).min()))
            missing=[]
            prop[ix]=0
            for j,r in enumerate(chunk):
                if r['source']=='spin':
                    key=r['spin'],r['az']
                    if key in stored:
                        prop[ix[j]]=stored[key];hits+=1
                    else:
                        missing.append(j)
            if missing:
                prop[ix[missing]]=encode_chunks(teacher,images[missing],device,False).cpu().numpy()
    tokens.flush();prop.flush()
    assert worst>=.9999
    frozen=Path('/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')
    save(f'cache_{shard}/done.json',dict(first=int(ids[0]),end=int(ids[-1])+1,seconds=time.monotonic()-start,
         raw_cache_cosine_min=worst,proposed_hits=hits, prior_tokens_reused=reused,frozen_sha=sha256(frozen),teacher_sha=PROPOSED_SHA,
         manifest_sha=sha256(OUT/'manifest.json'),tokens_sha=sha256(folder/'tokens.npy'),proposed_sha=sha256(folder/'proposed.npy')))
