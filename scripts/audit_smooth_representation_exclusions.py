"""Reconstruct the historical grouping from train SHA records and split metadata."""
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from smooth_representation_groups import image_key, secondary_links
import json
from smooth_representation_data import OUT, AN, ROOT, Components, read, sha256, load_items, family_key

DEST=OUT.parent/'main_seed0'
def write(name, obj):
    p=DEST/name;tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False));tmp.replace(p)

def main():
    m=read(OUT/'manifest.json'); groups=read(ROOT/'outputs/abo_prep/split.json')['groups']
    items=load_items(); hard=Components(); full=Components(); reasons=defaultdict(set); meta={}
    protected={'dev64':set(read(AN/'whole_partial/manifest.json')['internal_holdout_families']),
               'hold48':set(read(AN/'masked_center/manifest.json')['holdout_families']),
               'spatial':{r['family'] for r in read(AN/'spatial_readout/split_manifest.json')['hold_rows']}}
    photos=defaultdict(list)
    def link(k,v):
        hard.link(k,v);full.link(k,v)
    for g in groups:
        for s in g['spin_ids']:
            k='s:'+s; fs=set()
            if g['split']!='train':reasons[k].add(g['split'])
            if g['quarantine']:reasons[k].add('quarantine')
            for l in g['listing_ids']:
                link(k,'l:'+l)
                if l not in items:
                    reasons[k].add('missing');continue
                entry=items[l]; f=family_key(entry,s);fs.add(f);link(k,'f:'+f)
                for i in entry['images']:
                    full.link(k,'i:'+i);photos[i].append((s,entry['main']==i))
            if len(fs)!=1:reasons[k].add('ambiguous')
            for name,fams in protected.items():
                if fs & fams:reasons[k].add(name)
            meta[s]=(fs,g['product_type'])
    rows=[(r['spin'],r['sha']) for r in m['rows'] if r['source']=='spin']+[(s,h) for s,a,h,_ in m['excluded']]
    for s,h in rows:link('s:'+s,'hash:'+h)
    for r in read(AN/'catalog_ma5_train/train_manifest.json')['train_rows']:
        link('s:'+r['spin_id'],'hash:'+sha256(Path(r['path'])))
    hr=defaultdict(set);fr=defaultdict(set)
    for k,why in reasons.items():
        hr[hard.root(k)].update(why);fr[full.root(k)].update(why)
    priority=['dev64','hold48','spatial','test','val','ambiguous','missing','quarantine']
    counts=Counter();spins=defaultdict(list); by_reason=Counter(); between=Counter()
    excluded=Counter(r[0] for r in m['excluded'])
    for s,n in excluded.items():
        k='s:'+s; direct=reasons[k];h=hr[hard.root(k)];f=fr[full.root(k)]
        assert f
        level,w=next((lev,w) for lev,w in [('direct',direct),('identity_or_actual_hash',h),('catalog_id_link',f)] if w)
        r=next(p for p in priority if p in w)
        key=level+'/'+r;counts[key]+=n;spins[key].append(s)
        by_reason[','.join(sorted(f))]+=n
        if level=='catalog_id_link':between[full.root(k)]+=n
    assert sum(counts.values())==84197
    assert all(not fr[full.root('s:'+s)] for s,h in rows if s not in excluded)
    # Test how many soft-only exclusions survive even without OTHER-image links.
    main_graph=Components()
    for s in meta:main_graph.link('s:'+s,hard.root('s:'+s))
    for i,uses in photos.items():
        for s,primary in uses:
            if primary:main_graph.link('s:'+s,'img:'+i)
    mr=defaultdict(set)
    for k,why in reasons.items():mr[main_graph.root(k)].update(why)
    soft=[s for key,ss in spins.items() if key.startswith('catalog') for s in ss]
    main_n=sum(excluded[s] for s in soft if mr[main_graph.root('s:'+s)])
    distinct={i:len(set(s for s,_ in uses)) for i,uses in photos.items()}
    cut=secondary_links(groups,items); reviewed=Components()
    for s in meta:reviewed.link('s:'+s,hard.root('s:'+s))
    for s,(fams,cat) in meta.items():
        for fam in fams:
            if not fam.startswith('singleton:'):
                reviewed.link('s:'+s,'model:'+fam.rsplit('|',1)[0])
    for i,uses in photos.items():
        for s,_ in uses:reviewed.link('s:'+s,image_key(i,meta[s][1],cut))
    rr=defaultdict(set)
    for k,why in reasons.items():rr[reviewed.root(k)].update(why)
    rec=[s for s in excluded if not rr[reviewed.root('s:'+s)]]
    lost=[s for s in set(s for s,h in rows)-set(excluded) if rr[reviewed.root('s:'+s)]]
    # Check the *original downstream gallery*, which predates this training graph.
    with np.load(AN/'frozen_invertible_pilot/fit_features.npz') as features:
        reference_spins=sorted(set(features['spins'].tolist()))
    historical=read(AN/'spatial_readout/split_manifest.json')['spin_family']
    query=read(AN/'instance_aware/multiview_lock.json')['eval']
    constraints={}
    for label,graph in [('identity_or_exact_image',hard),('reviewed',reviewed),('original_conservative',full)]:
        by_comp=defaultdict(set)
        for spin in reference_spins:by_comp[graph.root('s:'+spin)].add(historical[spin])
        overlap={r['family']:sorted(by_comp[graph.root('s:'+r['spin_id'])]) for r in query}
        excluded_ref=sorted({f for fs in overlap.values() for f in fs})
        constraints[label]=dict(query_count=sum(bool(fs) for fs in overlap.values()),reference_count=len(excluded_ref),
                                connected_reference_families=excluded_ref,by_query=overlap)
    write('gallery_independence.json',dict(registered_query_families=len(query),reference_families=len(set(historical[s] for s in reference_spins)),graphs=constraints))
    # Secondary development reserve: historical validation only, never promote to confirmation.
    # Require a component independent even under the original, more conservative catalog closure.
    buckets=read(Path('/workspace/datasets/ABO/spin_buckets.json'))['spins']
    legacy_train={full.root('s:'+s) for s,v in buckets.items() if v=='train'}
    test={full.root('s:'+s) for g in groups if g['split']=='test' for s in g['spin_ids']}
    known={full.root('s:'+s) for s,(families,_) in meta.items() if any(families & x for x in protected.values())}
    gallery={r['family'] for r in m['rows'] if r['source']=='spin'}
    eligible=defaultdict(list);stats=Counter()
    gallery_cats={meta[s][1] for s,v in buckets.items() if v=='train'}
    for s,v in sorted(buckets.items()):
        if v!='val':continue
        root=full.root('s:'+s);fams,cat=meta[s]
        if root in test:stats['official_test_component']+=1;continue
        if root in legacy_train or root in known:stats['previous_train_or_protected_component']+=1;continue
        if len(fams)!=1 or reasons['s:'+s]-{'val'} or cat not in gallery_cats:stats['ambiguous_or_unsupported']+=1;continue
        eligible[root].append(dict(spin=s,family=next(iter(fams)),category=cat))
    selected=[dict(component=k,representative=ss[0],all_spins=ss) for k,ss in sorted(eligible.items()) if len({i['category'] for i in ss})==1]
    write('abo_secondary_dev_reserve.json',dict(source_spins=418,ledger='historical model selection; secondary development only',
          evaluated=False,scope='QC and known group IDs, no new scores',excluded_by_priority=stats,units=selected,
          categories=Counter(u['representative']['category'] for u in selected)))
    print('secondary screened',len(cut),'recovered',len(rec),sum(excluded[s] for s in rec),'newly blocked',len(lost),flush=True)
    write('reviewed_links.json',dict(cut=sorted(cut),recovered=sorted(rec),newly_blocked=sorted(lost),
          safe_rule='Only non-primary catalog IDs shared exclusively by unambiguous listings across distinct physical product kinds; retain links within kind, bind brand/model across types, remove bridging photos from all training images.'))
    write('exclusion_audit.json',dict(counts=counts,spins=spins,component_reason_overlaps=by_reason,soft_components=between,
          soft_main_only_conflict=main_n,soft_count=sum(excluded[s] for s in soft),
          largest_shared_image_ids=sorted(distinct.items(),key=lambda kv:-kv[1])[:25],
          source_manifest=sha256(OUT/'manifest.json')))
    print(counts,'soft main links',main_n,'soft components',between.most_common(12),flush=True)
if __name__=='__main__':main()
