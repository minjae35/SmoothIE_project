"""Read only selected ILSVRC2012 train members from byte-addressable class TARs."""
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
from urllib.parse import urljoin
from huggingface_hub import get_token

import requests

INDEX = "https://huggingface.co/datasets/AlienKevin/imagenet-1k/resolve/7864e8a21416c48304bba492d2be7cfec52ffa6d/imagenet_train_index_overall.json"
INDEX_SHA = "0981ffd1a087df04a67c4f31c57945edc0cae68cf8248f9ab5a50eb1398a8ba2"
TARS = "https://huggingface.co/datasets/khanhvinh9/imagenet/resolve/197f41f5756aae0afedcaf34bd081a9005ee177d/train"
MEMBER = re.compile(r"(n\d{8})\.tar/(\1_\d+\.JPEG)")


def catalog(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/"imagenet_train_index_overall.json"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
            tmp = Path(f.name)
        try:
            with requests.get(INDEX, stream=True, timeout=(10,60)) as response, tmp.open("wb") as f:
                response.raise_for_status()
                for chunk in response.iter_content(1024*1024):
                    f.write(chunk)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != INDEX_SHA:
                raise ValueError("Unexpected train member index")
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != INDEX_SHA:
        raise ValueError("Invalid cached train member index")
    return json.loads(data)


def members(rows):
    bases = {}
    files = {}
    for r in rows:
        match = MEMBER.fullmatch(r["name"])
        if not match or r["offset"] < 512 or r["offset"] % 512 or r["size"] <= 0:
            raise ValueError("Invalid train catalog entry")
        group, name = match.groups()
        rel = f"{group}/{name}"
        if rel in files:
            raise ValueError(f"Duplicate member {rel}")
        files[rel] = r["offset"],r["size"]
        bases[group] = min(bases.get(group,r["offset"]),r["offset"])
    if len(files)!=1281167 or len(bases)!=1000:
        raise ValueError("Incomplete ILSVRC2012 train catalog")
    # Subtract first payload offset to obtain the member HEADER offset inside the inner TAR.
    return {p:(offset-bases[p.split("/")[0]],size) for p,(offset,size) in files.items()}


_sessions = threading.local()
_redirects = {}
_locks = [threading.Lock() for _ in range(64)]


def session():
    if not hasattr(_sessions,"client"):
        _sessions.client=requests.Session()
    return _sessions.client


def download_url(group):
    with _locks[hash(group)%len(_locks)]:
        item=_redirects.get(group)
        if item and item[0]>monotonic():
            return item[1]
        url=f"{TARS}/{group}.tar"
        token=get_token()
        headers={"Authorization":"Bearer "+token} if token else {}
        with session().get(url,headers=headers,stream=True,allow_redirects=False,timeout=(10,30)) as r:
            r.raise_for_status()
            if not r.is_redirect:
                raise ValueError("Missing pinned TAR redirect")
            location=urljoin(url,r.headers["Location"])
        _redirects[group]=(monotonic()+1500,location)
        return location


def fetch_member(dest, group, offset, size, expected):
    end = offset+511+size
    headers = {"Range":f"bytes={offset}-{end}", "Accept-Encoding":"identity"}
    url = download_url(group)
    with session().get(url, headers=headers, stream=True, timeout=(10,45)) as response:
        if response.status_code in (429,500,502,503,504):
            response.raise_for_status()
        content_range = response.headers.get("Content-Range","")
        if response.status_code != 206 or not re.fullmatch(fr"bytes {offset}-{end}/[0-9]+",content_range):
            raise ValueError("Range not honored; refusing full TAR")
        payload = response.raw.read(size+513)
    if len(payload) != size+512:
        raise ValueError("Incomplete or oversized TAR range")
    entry = tarfile.TarInfo.frombuf(payload[:512],"utf-8","strict")
    rgb = payload[512:]
    digest = hashlib.sha256(rgb).hexdigest()
    if not entry.isfile() or entry.name != dest.name or entry.size != size or (expected and digest!=expected):
        raise ValueError(f"Train member or content SHA mismatch: {dest.name}")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(rgb)
            f.flush()
            os.replace(tmp,dest)
        finally:
            tmp.unlink(missing_ok=True)
    return digest


def materialize(chosen, root, files):
    """chosen is a validated iterable of (canonical relative path, expected content SHA)."""
    rows=list(chosen)
    if len({p for p,_ in rows})!=len(rows) or any(p not in files for p,_ in rows):
        raise ValueError("Unknown or repeated selected member")
    def one(item):
        rel,digest=item
        dest=root/rel
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Local content changed: {rel}")
            return
        offset,size=files[rel]
        for attempt in range(4):
            try:
                fetch_member(dest,rel.split("/")[0],offset,size,digest)
                return
            except (requests.ConnectionError,requests.Timeout,requests.HTTPError):
                if attempt==3:
                    raise
                sleep(2**attempt)
    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(one,rows):
            pass
