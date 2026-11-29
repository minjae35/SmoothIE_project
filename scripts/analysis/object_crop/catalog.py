import json
from common import OUT,MANIFEST
import concurrent.futures
import gzip
import hashlib
import os
from pathlib import Path
from objaverse_sources import DATA,API,REV,LIST_URL,LIST_DIGEST,BASE,MAN,fetch,http,budget

def gate():
    import hashlib
    d=json.loads((OUT/"decision.json").read_text())
    if not d["passed"] or d["n_eligible"]<20 or d["protocol_sha256"]!=hashlib.sha256((MANIFEST/"protocol.json").read_bytes()).hexdigest():
        raise RuntimeError("Locked crop panel failed or protocol changed")

def run():
    gate()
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


if __name__=="__main__":run()
