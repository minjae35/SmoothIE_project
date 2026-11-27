"""Audit protected ABO identities using provider metadata only. Never GET a JPEG."""
import csv
import gzip
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from smoothie.data.store import abo_training_root, dataset_root

from formation_abo_lock import MAIN,OUT,ROOT,read,require,sha

SOURCE="https://amazon-berkeley-objects.s3.amazonaws.com/"
PREFIX="spins/original/"
NS="{http://s3.amazonaws.com/doc/2006-03-01/}"


def load_metadata():
    groups=read(ROOT/"outputs/abo_prep/split.json")["groups"]
    test={s for g in groups if g["split"]=="test" for s in g["spin_ids"]}
    fit={(r["spin"],r["az"]):r for r in read(MAIN/"data/manifest.json")["rows"]
         if r["source"]=="spin" and r["role"]=="fit"}
    ids={"fit":set(),"test":set()}
    target={}
    fixture=dataset_root("abo_spin_metadata")
    with gzip.open(fixture,"rt") as f:
        for row in csv.DictReader(f):
            key=row["spin_id"],int(row["azimuth"])
            role="test" if key[0] in test else ("fit" if key in fit else None)
            if role:
                ids[role].add(row["image_id"])
                target[PREFIX+row["path"]]=role
    require(len(ids["test"])==87120 and len(ids["fit"])==39623,"ABO spin metadata coverage changed")
    require(not ids["fit"]&ids["test"],"ABO provider identity overlap")
    return target,fixture


def list_prefix(key_group):
    prefix,allowed=key_group
    allowed=set(allowed)
    met={}
    s=requests.Session()
    retry=Retry(total=4,backoff_factor=.5,status_forcelist=[429,500,502,503,504])
    s.mount("https://",HTTPAdapter(max_retries=retry))
    query={"list-type":"2","prefix":PREFIX+prefix+"/","max-keys":1000}
    while True:
        res=s.get(SOURCE,params=query,timeout=(10,45))
        res.raise_for_status()
        node=ET.fromstring(res.content)
        for item in node.findall(NS+"Contents"):
            key=item.findtext(NS+"Key")
            if key in allowed:
                met[key]=[int(item.findtext(NS+"Size")),item.findtext(NS+"ETag").strip('"')]
        token=node.findtext(NS+"NextContinuationToken")
        if not token:break
        query["continuation-token"]=token
    require(set(met)==allowed,f"Incomplete provider list for {prefix}")
    return met


def main():
    from collections import defaultdict
    target,fixture=load_metadata()
    prefixes=defaultdict(list)
    for path in target:
        prefixes[path[len(PREFIX):].split("/")[0]].append(path)
    all_metadata={}
    with ThreadPoolExecutor(12) as pool:
        for rows in pool.map(list_prefix,sorted(prefixes.items())):
            all_metadata.update(rows)
    out=OUT/"abo_provider_metadata.json"
    out.write_text(json.dumps(all_metadata,separators=(",",":"),sort_keys=True)+"\n")
    keys={k:{tuple(all_metadata[p]) for p in target if target[p]==k} for k in ("fit","test")}
    require(all(re.fullmatch("[0-9a-f]{32}",etag) for _,etag in keys["fit"]|keys["test"]),"Non-single-part ETags present")
    # Explicitly validate the catalog tag against local fit bytes.
    train_root=abo_training_root()
    def check(path):
        rel=path[len(PREFIX):]
        data=(train_root/rel).read_bytes()
        return all_metadata[path]==[len(data),hashlib.md5(data,usedforsecurity=False).hexdigest()]
    with ThreadPoolExecutor(8) as pool:
        require(all(pool.map(check,[p for p in target if target[p]=="fit"])),"Fit ETag mismatch")
    report=dict(provider=SOURCE,split_metadata_sha=sha(fixture),provider_metadata_sha=sha(out),
        fit_ids=39623,test_ids=87120,identity_overlap=0,fit_tags_matched_local_md5=39623,
        fit_test_etag_size_overlap=len(keys["fit"]&keys["test"]),sealed_pixel_bytes_received=0,
        official_test_per_file_sha256="not present in ListObjectsV2")
    (OUT/"abo_provider_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()


def verify_families():
    from collections import defaultdict
    from smooth_representation_data import Components,load_items,family_key
    from smooth_representation_groups import image_key,secondary_links
    rows=read(MAIN/"data/manifest.json")["rows"]
    fit={r["spin"] for r in rows if r["role"]=="fit" and r["source"]=="spin"}
    monitor={r["spin"] for r in rows if r["role"]=="monitor" and r["source"]=="spin"}
    groups=read(ROOT/"outputs/abo_prep/split.json")["groups"]
    test={s for g in groups if g["split"]=="test" for s in g["spin_ids"]}
    items=load_items(); cut=secondary_links(groups,items)
    require(cut==set(read(MAIN/"reviewed_links.json")["cut"]),"Reviewed linkage rule changed")
    graph=Components()
    listing=defaultdict(set);family=defaultdict(set);missing=set()
    for g in groups:
        for spin in g["spin_ids"]:
            node="s:"+spin
            for item in g["listing_ids"]:
                listing[spin].add(item)
                graph.link(node,"l:"+item)
                if item not in items:
                    missing.add(spin)
                    continue
                r=items[item];f=family_key(r,spin)
                graph.link(node,"f:"+f)
                family[spin].add(f)
                if not f.startswith("singleton:"):
                    graph.link(node,"model:"+f.rsplit("|",1)[0])
                for image in r["images"]:
                    graph.link(node,image_key(image,g["product_type"],cut))
    def units(spins):
        return dict(spin=set(spins),listing=set().union(*(listing[s] for s in spins)),
                    family=set().union(*(family[s] for s in spins)),
                    component={graph.root("s:"+s) for s in spins})
    a,b,c=map(units,(fit,test,monitor))
    result=dict(fit_counts={k:len(v) for k,v in a.items()},test_counts={k:len(v) for k,v in b.items()},
                fit_test={k:len(v&b[k]) for k,v in a.items()},fit_monitor={k:len(v&c[k]) for k,v in a.items()},
                fit_missing_listing=len(fit&missing),test_missing_listing=len(test&missing),
                uninformative_test_singleton_keys=sum(f.startswith("singleton:") for f in b["family"]))
    require(not any(result["fit_test"].values()) and not any(result["fit_monitor"].values()),"Product split overlap")
    (OUT/"abo_families_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


def verify_etag_conditions():
    """Check every sealed object's HTTP metadata. A HEAD response never contains the object body."""
    from collections import Counter
    import threading
    src=read(OUT/"abo_provider_metadata.json")
    target,_=load_metadata()
    keys=sorted(k for k,v in target.items() if v=="test")
    local=threading.local()
    def head(key):
        if not hasattr(local,"s"):
            local.s=requests.Session()
            retry=Retry(total=5,backoff_factor=.5,status_forcelist=[429,500,502,503,504])
            local.s.mount("https://",HTTPAdapter(max_retries=retry))
        n,tag=src[key]
        with local.s.head(SOURCE+key,headers={"If-Match":'"'+tag+'"',"x-amz-checksum-mode":"ENABLED"},
                          timeout=(8,25)) as r:
            r.raise_for_status()
            alg=r.headers.get("x-amz-server-side-encryption","plaintext")
            require(alg in ("plaintext","AES256") and not r.headers.get("x-amz-server-side-encryption-customer-algorithm"),
                    "ETag is not MD5 under this encryption mode")
            require(not r.headers.get("x-amz-mp-parts-count") and re.fullmatch("[a-f0-9]{32}",tag)
                    and r.headers.get("ETag","").strip('"')==tag and int(r.headers["Content-Length"])==n,
                    "Version, content length or single-part tag mismatch")
            return alg
    log=OUT/"abo_test_header_receipts.tsv"
    verified={}
    if log.exists():
        for line in log.read_text().splitlines():
            key,tag,alg=line.split("\t")
            require(key in src and src[key][1]==tag and alg in ("plaintext","AES256"),"Invalid stored receipt")
            verified[key]=alg
    with log.open("a") as f, ThreadPoolExecutor(100) as pool:
        todo=[k for k in keys if k not in verified]
        for ix in range(0,len(todo),1000):
            block=todo[ix:ix+1000]
            for key,alg in zip(block,pool.map(head,block)):
                f.write(f"{key}\t{src[key][1]}\t{alg}\n")
                verified[key]=alg
            f.flush()
            if ix%10000==0:print("verified sealed object headers",len(verified),flush=True)
    require(len(verified)==len(keys),"Missing sealed object metadata")
    report=dict(test_count=len(verified),encryption=dict(Counter(verified.values())),singlepart_hex_tags=len(verified),
                header_receipts_sha256=sha(log),metadata_sha256=sha(OUT/"abo_provider_metadata.json"),
                sealed_rgb_bytes=0,authority="https://docs.aws.amazon.com/AmazonS3/latest/API/API_Object.html")
    (OUT/"abo_test_etag_semantics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
