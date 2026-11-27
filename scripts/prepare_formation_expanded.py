"""Materialize only unused eligible members of the previously sealed ImageNet parent pool."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
from time import sleep
import zlib
import requests
from PIL import Image
from formation_id_subset import OUT, MAIN, DATA, TRAIN, STAGE, protected_hashes, write
from formation_imagenet_ranges import catalog, members, fetch_member
from formation_abo_lock import read, require, sha
from formation_protection import load_metadata

DEST=OUT.parent/"formation_ssl_15360"


def prepare():
    DEST.mkdir(exist_ok=True)
    require(not (DEST/"expanded_roles.json").exists(),"Expanded manifest already sealed")
    lock=read(OUT/"data_lock.json")
    for name,h in lock["files"].items():
        require(sha(OUT/name)==h,"Source lock changed: "+name)
    roles=read(STAGE/"roles.json")
    pool=read(STAGE/"fit_pool_ids.json")
    rejected=read(STAGE/"rejections.json")
    fixed={p:h for pairs in roles.values() for p,h in pairs}
    blocked={p for _,p,_,_ in rejected}
    known=protected_hashes()
    require(sha(OUT/"abo_provider_metadata.json")==read(OUT/"abo_provider_check.json")["provider_metadata_sha"],"ABO metadata changed")
    metadata=read(OUT/"abo_provider_metadata.json")
    test={tuple(metadata[k]) for k,v in load_metadata()[0].items() if v=="test"}
    toy_manifest=MAIN.parents[1]/"toybox_external/manifest.json"
    require(sha(toy_manifest)==lock["toybox_crc_manifest_sha"],"Protected CRC manifest changed")
    toy={v[3] for v in read(toy_manifest)["frames"].values()}
    files=members(catalog(DATA/"ILSVRC2012_metadata"))
    require(len(pool)==len(set(pool))==65536,"Parent drift")
    def inspect(rel):
        dest=TRAIN/rel
        offset,size=files[rel]
        if not dest.exists():
            for i in range(5):
                try:
                    fetch_member(dest,rel.split("/")[0],offset,size,fixed.get(rel))
                    break
                except (requests.RequestException,OSError):
                    if i==4:raise
                    sleep(2**i)
        raw=dest.read_bytes()
        require(len(raw)==size,"Unexpected size")
        with Image.open(BytesIO(raw)) as im:
            im.convert("RGB").load()
        h=sha256(raw).hexdigest()
        barred=(h in known or (size,md5(raw,usedforsecurity=False).hexdigest()) in test or
                (raw.startswith(b"\x89PNG\r\n\x1a\n") and zlib.crc32(raw) in toy))
        return h,barred
    seen=set()
    with ThreadPoolExecutor(36) as workers:
        for rel,(h,barred) in zip(fixed,workers.map(inspect,fixed)):
            require(h==fixed[rel] and h not in seen and not barred,"Historical role mismatch")
            seen.add(h)
        todo=[p for p in pool if p not in blocked and p not in fixed]
        require(len(todo)==40955,"Wrong expansion")
        for start in range(0,len(todo),512):
            block=todo[start:start+512]
            for p,(h,barred) in zip(block,workers.map(inspect,block)):
                if barred or h in seen:
                    rejected.append(["fit",p,h,"protected" if barred else "duplicate"])
                else:
                    roles["fit"].append([p,h]);seen.add(h)
            if start%4096==0:print("verified additional candidates",start+len(block),flush=True)
    write(DEST/"expanded_roles.json",roles)
    write(DEST/"imagenet_fit.json",[str(TRAIN/p) for p,_ in roles["fit"]])
    write(DEST/"rejections.json",rejected)
    print("verified total fit",len(roles["fit"]),flush=True)


if __name__=="__main__":
    prepare()
