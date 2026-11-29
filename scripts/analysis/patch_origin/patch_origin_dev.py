"""One development-only patch origin comparison with a fixed Frozen gallery."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ('src','scripts','scripts/analysis','scripts/analysis/factorized_cross_reconstruction')]
from evaluate import bootstrap, catalogs
from fit import AN, MAIN, OUT as FACT, read, digest
from pilot_whole_partial import shift_white
from distill_target_features import load_spins
from smoothie.models.frozen import FrozenEncoder, IMAGENET_MEAN, IMAGENET_STD
from cache_anchor_motion import local_distances, load_pair_table, RECORDS
from train_instance_aware import LOW, HIGH, family_scores
from pilot_second_order import collect_windows
from eval_smooth_representation_main import pose, family_flags, unit
from formation_geometry import ci
from summarize_smooth_representation import holm, spread
from smoothie.metrics.collapse import collapse_stats

OUT = AN/'patch_origin_dev'
META = AN/'viewpoint_identity_transitions/inputs.json'
CHECKPOINT = Path(torch.hub.get_dir())/'checkpoints/dinov2_vitb14_pretrain.pth'
OLD = AN/'frozen_5shift/shift_features.npz'
MV = AN/'instance_aware/multiview_lock.json'
LABELS = AN/'abo2000_multiview_diagnosis/features.npz'
FIT = AN/'frozen_invertible_pilot/fit_features.npz'
REF = MAIN/'dev_inputs/reference.npy'
ARMS = ('Frozen','Donor','Own')


def save(name, data):
    with (OUT/name).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False, default=lambda v:v.tolist())


def lock():
    files = [META, CHECKPOINT, OLD, FACT/'protocol.json', FACT/'catalog.npy', FACT/'exposure.json',
             MAIN/'dev_readout_lock.json', MV, LABELS, FIT, REF, RECORDS,
             ROOT/'outputs/abo_prep/train_tertiles.json',ROOT/'outputs/smoothie_train/pair_catalog.json',
             ROOT/'outputs/frozen_baseline/core50_manifest.json']
    rows = read(META)['abo']
    fam = [r['family'] for r in rows]
    assert fam == read(MAIN/'dev_readout_lock.json')['families'] and len(set(fam)) == 64
    order = sorted(range(len(rows)),key=lambda i:hashlib.sha256(('origin-v1|'+fam[i]).encode()).digest())
    donor = dict(zip(order,order[1:]+order[:1]))
    save('lock.json',dict(inputs={str(p):digest(p) for p in files},families=fam,donors=[donor[i] for i in range(len(fam))],
        phase="After existing crop, use ImageNet-normalized RGB. Sum squared channels over 16x16 pixels in each (row mod 14,col mod 14) bin. Float64, first maximum in row-major order. Translate by (-row,-col) modulo 14 represented in [-7,6], half ties -7. White constant fill, no wrap/interpolation. Zero-based coordinates.",
        match="SHA256(origin-v1|family) ascending cycle, next product gives all 72 origins at identical azimuth indices. Common fixed original catalog and category reference features for all arms.",
        endpoint="All eligible unexposed catalog products, bidirectional 5deg registered edges. Product-equal absolute top1 at start; newly wrong per all edges. Primary +.01 vs each comparator and no increase in onset. Categories cannot substitute. 10000 seed-0 paired product bootstrap. Centered one-sided margin test, IUT max across controls then historical Holm family (catalog, multiview category).",
        geometry="Official full 64/1199 and separately same enrolled products. Existing full-geometry gates D5 ratio <=.95, E and jerk <=.90, paired one-sided upper ratios <1; D5/D90 <1. Report primary subset results too.",
        preservation="ABO: D90 .90-1.10, rank/variance >=.90, pose one-sided upper +2.5 deg, category/nearest lower >=-.01 vs Frozen. Report contrasts against donor also. CORe50 identity NI outside requested ABO comparison, unverified. Prior +1pp inconclusive if bounds straddle margin; a ruled-out necessary contrast stops expansion. D5-only stops expansion.",
        core="No individual five-shift CLS found for identical CORe50 development queries/gallery; unconfirmed. No re-encoding."))
    print('Locked',flush=True)


def offsets(images):
    # Precompute exactly the 256 possible channel energies for raw uint8 values.
    lookup = ((np.arange(256)[:,None]/255 - np.array(IMAGENET_MEAN))/np.array(IMAGENET_STD))**2
    out=[]
    for image in images.reshape(-1,224,224,3):
        power=sum(lookup[image[:,:,c],c] for c in range(3))
        score=power.reshape(16,14,16,14).sum(axis=(0,2))
        row,col=np.unravel_index(score.argmax(),score.shape)
        out.append([(-col+7)%14-7,(-row+7)%14-7])
    return np.array(out,dtype='int8').reshape(-1,72,2)


def encode():
    protocol=read(OUT/'lock.json')
    rows=read(META)['abo']
    images=load_spins(rows)
    origin=offsets(images)
    donor=origin[protocol['donors']]
    assert all(i!=j for i,j in enumerate(protocol['donors']))
    np.savez(OUT/'offsets.npz',Own=origin,Donor=donor)
    with np.load(OLD) as old:
        assert list(old['spins'])==[r['spin_id'] for r in rows] and list(old['families'])==protocol['families']
        assert np.all(old['shifts'][0]==0)
        frozen=unit(old['raw'][:,:,0])
    tick=time.monotonic()
    encoder=FrozenEncoder('dinov2_vitb14','cuda:0')
    def cls(batch):
        return unit(encoder.encode(torch.from_numpy(np.stack(batch)).permute(0,3,1,2)).numpy())
    cos=np.sum(cls(images[:,0])*frozen[:,0],axis=-1)
    assert cos.min()>.99999
    bank={'Frozen':frozen}
    flat=images.reshape(-1,224,224,3)
    for arm,delta in [('Donor',donor),('Own',origin)]:
        moves=delta.reshape(-1,2)
        blocks=[]
        for i in range(0,len(flat),64):
            blocks.append(cls([shift_white(im,int(dx),int(dy)) for im,(dx,dy) in zip(flat[i:i+64],moves[i:i+64])]))
        bank[arm]=np.concatenate(blocks).reshape(frozen.shape)
        print('Encoded',arm,flush=True)
    np.savez(OUT/'cls.npz',**bank)
    save('encoding.json',dict(min_frozen_cos=cos.min(),gpu_session_seconds=time.monotonic()-tick,
                              checkpoint=digest(CHECKPOINT),counts=[len(rows),72]))


if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='encode':
        if not (OUT/'lock.json').exists():
            lock()
        encode()


def score():
    protocol=read(OUT/'lock.json')
    assert all(digest(Path(p))==h for p,h in protocol['inputs'].items())
    meta=read(META)
    rows=meta['abo']
    families=protocol['families']
    exposure=read(FACT/'exposure.json')['enrolled']
    gallery=unit(np.load(FACT/'catalog.npy'))
    assert len(gallery)==len(meta['catalog']) and not any(r['gallery_sha'] for r in exposure.values())
    pairs=load_pair_table({r['spin_id'] for r in rows})
    windows=collect_windows(rows,pairs,LOW,HIGH)
    assert len(windows)==1199
    banks=dict(np.load(OUT/'cls.npz'))
    def table(z):
        return {(r['spin_id'],a):z[i,a].astype(float) for i,r in enumerate(rows) for a in range(72)}
    base=table(banks['Frozen'])
    ref=np.load(REF,mmap_mode='r')[:,0]
    ends=np.load(FIT)['ends']
    assert ends[-1]==len(ref)
    means=unit(np.stack([unit(ref[start:end].astype('float32')).mean(0) for start,end in zip([0,*ends[:-1]],ends)]))
    old=np.load(LABELS)
    mv=read(MV)['eval']
    assert list(old['dev_ids'])==[r['family'] for r in mv]
    labels=old['dev_labels']
    groups=[np.flatnonzero(labels==v) for v in np.unique(labels)]
    stats={}
    scales={}
    per={}
    for arm,z in banks.items():
        cat=catalogs(z,gallery,meta)
        keep=[i for i,r in enumerate(rows) if r['item'] in cat and not exposure[r['item']]['overlap']]
        ids=[rows[i]['item'] for i in keep]
        assert len(keep)==55 and len(cat)==55
        t=table(z)
        dist=local_distances(t,rows,pairs,LOW,HIGH)
        geom=family_scores(base,t,windows,lambda _:True)
        assert sum(v['n'] for v in geom.values())==len(windows)
        pe=np.array(pose(rows,z))
        hits=family_flags(labels,old['fit_labels'],means,np.stack([z[families.index(r['family']),r['views']] for r in mv]))
        s={k:bootstrap([cat[item][k] for item in ids]) for k in ('top1','onset')}
        for subset,ix in [('',list(range(len(rows)))),('enrolled_',keep)]:
            for k in ('d5','d90','paired','jerk'):
                data=dist if k in ('d5','d90') else geom
                s[subset+k]=bootstrap([data[families[i]][k] for i in ix])
            s[subset+'d5_over_d90']=s[subset+'d5']/s[subset+'d90']
            s[subset+'pose']=bootstrap(pe[ix])
        for k,v in hits.items():
            s[k]=bootstrap(v,groups)
            in_enrolled=np.isin(old['dev_ids'],[families[i] for i in keep])
            sublab=labels[in_enrolled]
            s['enrolled_'+k]=bootstrap(v[in_enrolled],[np.flatnonzero(sublab==v) for v in np.unique(sublab)])
        stats[arm]=s
        scales[arm]={}
        for name,x in [('all',z),('enrolled',z[keep])]:
            c=x.mean(axis=1)
            d=((c[:,None]-c[None,:])**2).sum(axis=-1)
            scales[arm][name]=dict(**collapse_stats(x.reshape(-1,768)),between_sq=d[~np.eye(len(c),dtype=bool)].mean())
        per[arm]=dict(catalog=cat,distances=dist,geometry=geom,pose=dict(zip(families,pe)),
                      recognition={r['family']:{k:v[i] for k,v in hits.items()} for i,r in enumerate(mv)})
    save('per_product.json',per)
    def delta(ref,k):
        return stats['Own'][k]-stats[ref][k]
    refs=ARMS[:2]
    contrasts={a:{k:ci(delta(a,k)) for k in stats[a]} for a in refs}
    ratios={a:{k:ci(stats['Own'][k]/stats[a][k]) for k in stats[a] if k.split('_')[-1] in ('d5','d90','paired','jerk')} for a in refs}
    ps={k:{a:spread(delta(a,k)[0],delta(a,k)[1:],.01)['p'] for a in refs} for k in ('top1','category')}
    adj=holm({k:max(v.values()) for k,v in ps.items()})
    primary=adj['top1']<.05 and all(contrasts[a]['top1']['point']>=.01 and contrasts[a]['onset']['point']<=0 for a in refs)
    geometry={a:{k:ratios[a][k]['point']<=limit and ratios[a][k]['upper95']<1 for k,limit in [('d5',.95),('paired',.90),('jerk',.90)]} for a in refs}
    for a in refs:
        geometry[a]['d5_over_d90']=ratios[a]['d5_over_d90']['point']<1
    preserve={}
    for a in refs:
        lo=contrasts[a]
        preserve[a]=dict(category=lo['category']['lower95']>=-.01,nearest=lo['nearest']['lower95']>=-.01,
                         pose=lo['pose']['upper95']<=2.5,d90=.9<=ratios[a]['d90']['point']<=1.1)
        for k in ('mean_variance','normalized_effective_rank'):
            preserve[a][k]=scales['Own']['all'][k]>=.9*scales[a]['all'][k]
    ruled_out=any(contrasts[a]['top1']['upper95']<.01 for a in refs)
    if primary and all(all(v.values()) for v in geometry.values()) and all(all(v.values()) for v in preserve.values()):
        decision='ABO candidate for follow-up; external information preservation unconfirmed'
    elif ruled_out or (all(geometry[a]['d5'] for a in refs) and not primary):
        decision='STOP_EXPANSION'
    else:
        decision='UNCONFIRMED_NO_EXPANSION'
    save('results.json',dict(decision=decision,primary_status='passed' if primary else ('practical gain excluded for at least one comparator' if ruled_out else 'unconfirmed'),
        top1_holm=adj,margin_p=ps,top1_holm_across_comparators=holm(ps['top1']),geometry=geometry,abo_preservation=preserve,
        number=dict(families=len(rows),eligible=len(keep),catalog_images=len(gallery),edges=sum(per['Frozen']['catalog'][k]['edges'] for k in ids),
                    category_families=len(mv),enrolled_category_families=int(in_enrolled.sum()),windows=len(windows),
                    enrolled_windows=sum(per['Frozen']['geometry'][families[i]]['n'] for i in keep)),
        new_errors={a:sum(round(v['edges']*v['onset']) for v in per[a]['catalog'].values()) for a in ARMS},
        endpoints={a:{k:ci(v) for k,v in stat.items()} for a,stat in stats.items()},
        difference=contrasts,ratios=ratios,structure=scales,core50_shift_decomposition='unconfirmed: no individual development shift CLS cache',
        lock_sha256=digest(OUT/'lock.json'),feature_sha256=digest(OUT/'cls.npz')))


if __name__=='__main__' and sys.argv[1]=='score':
    score()
