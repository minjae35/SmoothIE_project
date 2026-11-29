"""Resolve Objaverse candidate licenses and immutable download hashes after NAVI passes."""
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from resources import CACHE, LOG, MAN, ROOT, budget

REV="556637099bf4fa79ea7b239d0d9c328b8a2e9ac8"
API="https://huggingface.co/api/datasets/allenai/objaverse"
BASE=f"https://huggingface.co/datasets/allenai/objaverse/resolve/{REV}/"
LIST_URL="https://raw.githubusercontent.com/qq456cvb/3DCorrEnhance/d7a6b4663dc9d9979d26015df2a7f137f753340b/data/10k.txt"
LIST_DIGEST="800e6ec60205122246ec5318348c42c8d24ab64b87ba41bbcc3b6352c12575ea"
DATA=CACHE/"objaverse"


def require_gate():
    receipt=json.loads((LOG/"navi_decision.json").read_text())
    if not receipt["passed"] or receipt["n_eligible"]<20:
        raise RuntimeError("NAVI small-angle geometry threshold not reached")


def http():
    s=requests.Session()
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=(429,500,502,503,504),allowed_methods={"GET","POST"})))
    return s


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(row):
    path=DATA/row["path"]
    path.parent.mkdir(parents=True,exist_ok=True)
    expected=row["lfs"]["oid"]
    if path.exists():
        if path.stat().st_size!=row["size"] or digest(path)!=expected:
            raise RuntimeError(f"Existing checksum mismatch: {path}")
        return path
    budget(row["size"])
    partial=path.with_suffix(path.suffix+".part")
    pos=partial.stat().st_size if partial.exists() else 0
    if pos<row["size"]:
        with http() as s, s.get(BASE+row["path"],headers={"Range":f"bytes={pos}-"} if pos else {},stream=True,timeout=(20,90)) as res:
            res.raise_for_status()
            if pos and not res.headers.get("Content-Range","").startswith(f"bytes {pos}-"):
                raise RuntimeError("Server did not resume the requested offset")
            with partial.open("ab" if pos else "wb") as f:
                for part in res.iter_content(1<<20):
                    f.write(part)
    if partial.stat().st_size!=row["size"] or digest(partial)!=expected:
        raise RuntimeError(f"SHA256 mismatch: {partial}")
    partial.rename(path)
    return path


def run():
    require_gate()
    DATA.mkdir(exist_ok=True)
    with http() as s:
        res=s.get(LIST_URL,timeout=20)
        res.raise_for_status()
        if hashlib.sha256(res.content).hexdigest()!=LIST_DIGEST:
            raise ValueError("MEF source list changed")
        ordered=sorted(res.text.splitlines(),key=lambda x: hashlib.sha256(x.encode()).digest())
        ranks={x.split("/")[1]:i for i,x in enumerate(ordered)}
        paths=[f"glbs/{x}.glb" for x in ordered]
        infos={}
        for offset in range(0,len(paths),400):
            res=s.post(f"{API}/paths-info/{REV}",json={"paths":paths[offset:offset+400]},timeout=45)
            res.raise_for_status()
            infos.update({r["path"]:r for r in res.json() if r.get("lfs")})
        res=s.get(f"{API}/tree/{REV}/metadata",params={"limit":200},timeout=30)
        res.raise_for_status()
        shards=res.json()
    budget(sum(x["size"] for x in shards))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        fetched=list(pool.map(fetch,shards))
    metadata={}
    for shard in fetched:
        with gzip.open(shard,"rt") as f:
            for uid,rec in json.load(f).items():
                if uid in ranks:
                    author=rec.get("user") or {}
                    metadata[uid]=dict(license=rec.get("license"), name=rec.get("name"), source=rec.get("viewerUrl") or f"https://sketchfab.com/3d-models/{uid}",
                                       creator=author.get("displayName") or author.get("username"),creator_uid=author.get("uid"))
    rows=[]
    for i,p in enumerate(paths):
        uid=Path(p).stem
        r=infos.get(p,{})
        rows.append(dict(rank=i,uid=uid,path=p,size=r.get("size"),sha256=r.get("lfs",{}).get("oid"),**metadata.get(uid,{})))
    out=MAN/"objaverse_candidates.json"
    temp=out.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(revision=REV,source=LIST_URL,source_sha256=LIST_DIGEST,base_url=BASE,rows=rows),ensure_ascii=False))
    os.replace(temp,out)
    print("catalogue",len(rows),"remote LFS hashes",len(infos),"metadata",len(metadata),flush=True)


if __name__=="__main__":
    run()
