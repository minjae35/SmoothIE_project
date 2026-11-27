"""Deterministic, arm-independent index schedule. No feature access."""
from collections import Counter, defaultdict
from math import ceil
import numpy as np
from smooth_representation_data import OUT, read, save, sha256


def cycle(values, rng):
    while True:
        for i in rng.permutation(len(values)):
            yield values[i]


def build(manifest, role, seed, steps):
    rows, windows = manifest['rows'], manifest['windows']
    rng = np.random.default_rng(seed)
    source, spin, families, azimuth = (defaultdict(list) for _ in range(4))
    for i, row in enumerate(rows):
        if row['role'] != role:
            continue
        source[row['source']].append(i)
        if row['source'] == 'spin':
            spin[row['spin']].append(i)
            families[row['family']].append(i)
            azimuth[row['az']].append(i)
    motion = [i for i,w in enumerate(windows) if rows[w['slots'][2]]['role']==role]
    geometry = [i for i in motion if windows[i]['far']]
    weight = Counter(rows[windows[i]['slots'][2]]['family'] for i in geometry)
    pools = [geometry, motion, motion, source['spin'], source['catalog'], source['co3d']]
    draws = [16,8,8,64,32,32]
    epoch = max(ceil(len(p)/q) for p,q in zip(pools,draws))
    streams = [cycle(p,rng) for p in pools]
    family_stream = cycle(sorted(families),rng)
    negatives = {}
    for a,inds in azimuth.items():
        by_group=defaultdict(list)
        for i in inds:
            by_group[rows[i]['group']].append(i)
        negatives[a]=by_group
    batches=[]
    fallback=0
    for _ in range(min(steps, epoch) if role=='fit' and seed==0 else steps):
        g,pos,neg,ps,pc,pv=[[next(s) for i in range(q)] for s,q in zip(streams,draws)]
        selected={}
        while len(selected)<min(128,len(families)):
            fam=next(family_stream)
            if fam not in selected:
                selected[fam]=int(rng.choice(families[fam]))
        slots=[]; far=[]; var=[]; weights=[]; names=[]
        for i in g:
            w=windows[i]; r=rows[w['slots'][2]]
            slots.extend(w['slots']); far.append(int(rng.choice(w['far'])))
            var.extend(rng.choice(spin[r['spin']],2).tolist())
            weights.append(1/weight[r['family']]); names.append(w['id'])
        past=[]; now=[]; gallery=[]
        for i,direction in [(i,1) for i in pos]+[(i,-1) for i in neg]:
            views=windows[i]['slots']
            past.append(views[2-direction]); now.append(views[2])
            target,foil=views[2+2*direction],views[2-2*direction]
            r=rows[target]; groups=negatives[r['az']]
            same=[]; other=[]
            for group,inds in groups.items():
                if group==r['group']:continue
                (same if rows[inds[0]]['category']==r['category'] else other).append(group)
            groups_used=rng.choice(same,min(8,len(same)),replace=False).tolist()
            n_other=8-len(groups_used)
            groups_used.extend(rng.choice(other,n_other,replace=False).tolist())
            fallback+=n_other
            gallery.append([target,foil]+[int(rng.choice(groups[k])) for k in groups_used])
        batches.append(dict(geometry=slots+far+var,weights=weights,names=names,h=list(selected.values()),
                            diversity=ps+pc+pv,past=past,now=now,gallery=gallery))
    return batches,dict(epoch_steps=epoch,geometry_windows=len(geometry),motion_directed=2*len(motion),
                        h_families_per_batch=min(128,len(families)),other_category_negative_draws=fallback)


def lock():
    if (OUT/'schedule.json').exists():
        return
    m=read(OUT/'manifest.json')
    data={}; sizes={}
    for key,role,seed,n in [('updates','fit',0,250),('fit','fit',810,8),('monitor','monitor',811,8)]:
        data[key],sizes[key]=build(m,role,seed,n)
    save('schedule.json',dict(**data,sizes=sizes,manifest_sha=sha256(OUT/'manifest.json')))
    (OUT/'schedule.sha256').write_text(sha256(OUT/'schedule.json')+'\n')
    print(sizes, flush=True)

if __name__=='__main__':lock()
