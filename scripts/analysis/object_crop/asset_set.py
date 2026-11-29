"""Build the fixed hash-order cohort and keep immutable GLBs in tmpfs."""
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import re
import time
from pathlib import Path
import numpy as np
from common import MANIFEST,OUT,WORK,budget,dump
from catalog import gate
from gltf_scene import Scene, Unsupported
from objaverse_sources import DATA, fetch
from navi_panel import MAN

def textkey(s):
    return re.sub(r'[^a-z0-9]+','',s.lower())
def validate(row):
    path=DATA/row['path'];prior=path.exists()
    for attempt in range(4):
        try:
            path=fetch(dict(path=row['path'],size=row['size'],lfs={'oid':row['sha256']}))
            break
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)
    try:
        s=Scene(path)
        return dict(key=s.geometry_key(),occupancy=base64.b64encode(s.occupancy_key()).decode(),
                    texture_keys=s.texture_key(),faces=len(s.faces),vertices=len(s.v),parts=len(s.parts)),prior
    except (Unsupported,ValueError,KeyError,IndexError,TypeError,BufferError,OSError,struct_error) as e:
        return dict(reject=f'{type(e).__name__}: {str(e)[:110]}'),prior

from struct import error as struct_error
def run():
    gate()
    cat=json.loads((MAN/'objaverse_candidates.json').read_text())
    rows=cat['rows']; ext=json.loads((MANIFEST/'external_fingerprints.json').read_text())
    report=MANIFEST/'asset_intake.jsonl'
    cached={r['uid']:r for r in [json.loads(x) for x in report.read_text().splitlines()] } if report.exists() else {}
    seen_sha=set();seen_key={r['key'] for r in ext if 'key' in r}
    known_occ=[np.frombuffer(base64.b64decode(r['occupancy']),np.uint8) for r in ext if r.get('occupancy')]
    labels={textkey(x) for x in json.loads((MAN/'navi_inventory_summary.json').read_text())['objects']}
    abo={p.stem.lower() for p in Path('/workspace/datasets/ABO/3dmodels').rglob('*.glb')}
    accepted=[];opened=set()
    def quick(r):
        if not r.get('sha256') or not r.get('creator') or not r.get('source'):return 'missing immutable bytes or credit'
        lic=r.get('license') or ''
        if isinstance(lic,dict):lic=lic.get('slug') or lic.get('label') or ''
        if lic.lower() not in {'by','by-sa','cc0','cc-by','cc-by-sa','cc attribution','cc attribution-sharealike'}:return 'license outside selected CC0/BY/BY-SA cohort'
        if r['size']>200<<20:return 'single file memory budget'
        name=textkey(r.get('name') or '')
        if name in labels or any(k in name for k in abo):return 'matched external identity'
        return None
    def append(record,log):
        print(json.dumps(record,ensure_ascii=False),file=log,flush=True)
    def register(row,e):
        accepted.append(dict(row,**{k:v for k,v in e.items() if k not in ('occupancy','uid','rank','status')},split='train' if len(accepted)<1024 else 'dev'))
        seen_sha.add(row['sha256']);seen_key.add(e['key'])
        known_occ.append(np.frombuffer(base64.b64decode(e['occupancy']),np.uint8))
    pc=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    threads=8
    with report.open('a',buffering=1) as log, cf.ThreadPoolExecutor(threads) as pool:
        offset=0
        while offset<len(rows):
            block=rows[offset:offset+min(threads,1152-len(accepted))]
            if not block:break
            futures={}
            for row in block:
                u=row['uid']; reason=quick(row)
                if u not in cached and not reason:
                    futures[u]=pool.submit(validate,row)
            for row in block:
                u=row['uid']
                if u in cached:
                    e=cached[u]
                    if e['status']=='accepted':
                        if not (DATA/row['path']).exists(): fetch(dict(path=row['path'],size=row['size'],lfs={'oid':row['sha256']}))
                        register(row,e)
                    continue
                reason=quick(row)
                e,prior=({},True) if reason else futures[u].result()
                reason=reason or e.get('reject')
                if not reason and (row['sha256'] in seen_sha or e['key'] in seen_key):reason='exact file or normalized geometry duplicate'
                if not reason and known_occ:
                    b=np.frombuffer(base64.b64decode(e['occupancy']),np.uint8)
                    # Coarse geometry screening; only remove near-identical occupancy.
                    a=np.asarray(known_occ)
                    j=pc[a&b].sum(1)/np.maximum(1,pc[a|b].sum(1))
                    if np.any(j>=.975):reason='coarse geometry Jaccard >= .975'
                if reason:
                    append(dict(uid=u,rank=row['rank'],status='excluded',reason=reason,sha256=row.get('sha256')),log)
                    if not prior:
                        # Only a disposable download created by this call; its release/hash is recorded.
                        (DATA/row['path']).unlink(missing_ok=True)
                else:
                    append(dict(uid=u,rank=row['rank'],status='accepted',**e),log)
                    register(row,e)
            if len(accepted)%100<threads:print('accepted',len(accepted),'examined',offset+len(block),flush=True)
            offset+=len(block)
            if len(accepted)==1152:break
        if len(accepted)!=1152:raise RuntimeError(f'Qualified only {len(accepted)} assets')
    dump(MANIFEST/'assets.json',dict(revision=cat['revision'],base_url=cat['base_url'],assets=accepted))

if __name__=='__main__':run()
