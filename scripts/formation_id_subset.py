"""Approved ID-ranked ImageNet amendment. Only active train images are requested."""
import csv
import gzip
import hashlib
import json
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import requests
from PIL import Image

from formation_abo_lock import ROOT,OUT,MAIN,read,require,sha
from formation_imagenet_ranges import INDEX_SHA,TARS,catalog,members,fetch_member

from smoothie.data.store import dataset_root

DATA=dataset_root("formation_data")
TRAIN=DATA/"ImageNet_formation_v3/train"
SEED="SmoothIE-Formation-SSL-v3-ID-v1/seed0/"
STAGE=OUT/"imagenet_id_subset"
RANKING="Within each WNID reserve 5 reference then 5 query; remaining ID order: 65536 fit candidates then 4096 monitor. Deduplicate selected bytes across roles."
ICUB=dataset_root("icub_digest_index")


def write(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n")
    tmp.replace(path)


def protected_hashes():
    m=read(MAIN/"data/manifest.json")
    denied={r["sha"] for r in m["rows"]} | {r[2] for r in m["excluded"]}
    with (ROOT/"docs/records/migration_manifest.tsv").open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if Path(r["path"]).is_relative_to(DATA) or r["path"].startswith("/workspace/datasets/"):
                denied.add(r["sha256"])
    with gzip.open(ICUB,"rt") as f:
        denied.update(r["sha256"] for r in csv.DictReader(f,delimiter="\t"))
    return denied


def ordered(files):
    return sorted(files,key=lambda p:(hashlib.sha256((SEED+p).encode("ascii")).digest(),p))


def acquire():
    files=members(catalog(DATA/"ILSVRC2012_metadata"))
    order=ordered(files)
    denied=protected_hashes()
    STAGE.mkdir(exist_ok=True)
    expected=dict(fit=24576,monitor=4096,reference=5000,query=5000)
    roles={key:[] for key in expected}
    seen=set()
    rejected=[]
    tried=set()
    by_class=defaultdict(list)
    for rel in order:
        by_class[rel.split("/")[0]].append(rel)
    def get(rel):
        dest=TRAIN/rel
        offset,size=files[rel]
        for i in range(5):
            try:
                if dest.is_file():
                    require(dest.stat().st_size==size,f"Wrong cached size for {rel}")
                    digest=sha(dest)
                else:
                    digest=fetch_member(dest,rel.split("/")[0],offset,size,None)
                break
            except (requests.Timeout,requests.ConnectionError,requests.HTTPError,OSError):
                if i==4:raise
                sleep(2**i)
        with Image.open(dest) as im:
            im.convert("RGB").load()
        return digest

    def add(pool,requests_for_roles):
        # Selection / duplicate priority is independent of network completion order.
        for start in range(0,len(requests_for_roles),256):
            block=requests_for_roles[start:start+256]
            for (role,rel),digest in zip(block,pool.map(get,[p for _,p in block])):
                tried.add(rel)
                if digest in denied or digest in seen:
                    rejected.append([role,rel,digest,"protected" if digest in denied else "duplicate"])
                else:
                    seen.add(digest)
                    roles[role].append([rel,digest])
            if start%2048==0: print("verified",sum(map(len,roles.values())),flush=True)

    with ThreadPoolExecutor(24) as pool:
        # Fill references first, then queries. For a rejected image scan the next
        # unused ID of that WNID. No class-dependent selection in the fit loader.
        for role in ("reference","query"):
            while len(roles[role])<5000:
                count=Counter(p.split("/")[0] for p,_ in roles[role])
                want=[]
                for wn in sorted(by_class):
                    need=5-count[wn]
                    if need:
                        candidates=[p for p in by_class[wn] if p not in tried][:need]
                        require(len(candidates)==need,"Semantic class depleted")
                        want.extend((role,p) for p in candidates)
                add(pool,want)
        rest=[p for p in order if p not in tried]
        fit_pool=rest[:65536]
        for role,candidates in (("fit",fit_pool),("monitor",rest[65536:])):
            offset=0
            while len(roles[role])<expected[role]:
                need=expected[role]-len(roles[role])
                batch=candidates[offset:offset+need]
                require(len(batch)==need,"ID pool exhausted")
                add(pool,[(role,p) for p in batch])
                offset+=need
    require(len(seen)==38672 and not seen&denied,"Selected SHA overlap")
    require(all(len(v)==expected[k] for k,v in roles.items()),"Role count mismatch")
    write(STAGE/"roles.json",roles)
    write(STAGE/"fit_pool_ids.json",fit_pool)
    write(STAGE/"rejections.json",rejected)
    write(STAGE/"receipt.json",dict(rule=RANKING,seed_prefix=SEED,catalog_sha=INDEX_SHA,source=TARS,
        original_members=len(files),role_counts={k:len(v) for k,v in roles.items()},protected_hashes_checked=len(denied),
        selected_content_overlaps=0,selected_bytes=sum(files[p][1] for v in roles.values() for p,_ in v),
        rejected=len(rejected),files={f:sha(STAGE/f) for f in ("roles.json","fit_pool_ids.json","rejections.json")}))
    print("ImageNet roles verified",flush=True)


if __name__=="__main__":
    acquire()
