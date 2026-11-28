"""Resolve actual fit exposure for the pre-existing catalog enrollment."""
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch

from fit import OUT, AN, DATA, MAIN, ROOT, read, digest, write
from pilot_whole_partial import catalog_canvas, frame_path, official_crop
from eval_catalog_retrieval import encode_pair
from smooth_representation_data import Components, family_key, load_items
from smooth_representation_groups import image_key


def overlap(meta):
    manifest = read(DATA/'manifest.json')
    schedule = np.load(OUT/'schedule.npy')
    trained = [manifest['rows'][i] for i in np.unique(schedule[:,:,:2])]
    fit_spins = {r['spin'] for r in trained}
    fit_families = {r['family'] for r in trained}
    fit_sha = {r['sha'] for r in trained}
    groups = read(ROOT/'outputs/abo_prep/split.json')['groups']
    listings = {listing for g in groups if fit_spins.intersection(g['spin_ids']) for listing in g['listing_ids']}
    # Rebuild the reviewed metadata links (including indirectly shared catalog images).
    graph = Components()
    items = load_items()
    cut = set(read(MAIN/'reviewed_links.json')['cut'])
    for g in groups:
        for s in g['spin_ids']:
            for item in g['listing_ids']:
                node = 's:'+s
                graph.link(node,'l:'+item)
                if item not in items:
                    continue
                fam = family_key(items[item],s)
                graph.link(node,'f:'+fam)
                if not fam.startswith('singleton:'):
                    graph.link(node,'model:'+fam.rsplit('|',1)[0])
                for image in items[item]['images']:
                    graph.link(node,image_key(image,g['product_type'],cut))
    for r in manifest['rows']:
        if r['source']!='co3d':
            graph.link('s:'+r['spin'],'hash:'+r['sha'])
    for spin,_,sha,_ in manifest['excluded']:
        graph.link('s:'+spin,'hash:'+sha)
    roots = {graph.root('s:'+s) for s in fit_spins}
    with ThreadPoolExecutor(8) as pool:
        gallery_sha = list(pool.map(digest,[Path(p['path']) for p in meta['catalog']]))
    gal = defaultdict(list)
    for r,h in zip(meta['catalog'],gallery_sha):
        gal[r['item_id']].append(h)
    audit = {}
    for r in meta['abo']:
        spin = r['spin_id']
        hashes = [digest(frame_path(spin,j)) for j in r['slots']]
        fields = dict(spin=spin in fit_spins,family=r['family'] in fit_families,listing=r['item'] in listings,
                      component=graph.root('s:'+spin) in roots,query_sha=sum(h in fit_sha for h in hashes),
                      gallery_sha=sum(h in fit_sha for h in gal[r['item']]))
        audit[r['item']] = dict(**fields,overlap=any(fields.values()))
    write('exposure.json',dict(actual_fit_images=len(trained),fit_spins=len(fit_spins),fit_families=len(fit_families),
                               enrolled=audit,catalog_images=len(gallery_sha)))


def prepare():
    meta = read(AN/'viewpoint_identity_transitions/inputs.json')
    overlap(meta)
    raw = np.load(MAIN/'dev_inputs/geometry.npy',mmap_mode='r')
    families = read(MAIN/'dev_readout_lock.json')['families']
    row = meta['abo'][0]
    j = row['slots'][0]
    cached = raw[families.index(row['family'])*72+j,0].astype(float)
    images = [catalog_canvas(r['path']) for r in meta['catalog']]
    t = time.monotonic()
    bank, cosine = encode_pair(images,official_crop(row['spin_id'],j,row['square']),cached,'frozen')
    torch.cuda.synchronize()
    write('catalog_time.json',dict(gpu_seconds=time.monotonic()-t,cache_match=cosine))
    assert cosine>.999
    np.save(OUT/'catalog.npy',bank)


if __name__=='__main__':
    prepare()
