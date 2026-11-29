"""Resumable pinned GCS download. One tmpfs file and checksummed byte ranges."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import time
import urllib.request
from resources import CACHE, LOG, MAN, budget

URL = "https://storage.googleapis.com/gresearch/navi-dataset/navi_v1.5.tar.gz?generation=1707137514572563"
SIZE = 31160363523
MD5 = "e97a3fbf63a9e8aad212f1d13f074dff"
DST = CACHE / "navi/navi_v1.5.tar.gz"
STATE = DST.parent / "verified_ranges.jsonl"


def local_hash(fd, start, end):
    sha = hashlib.sha256()
    while start < end:
        buf = os.pread(fd,min(4<<20,end-start),start)
        if not buf:
            return None
        sha.update(buf)
        start += len(buf)
    return sha.hexdigest()


def fetch(fd, interval):
    start, end = interval
    req = urllib.request.Request(URL,headers={"Range":f"bytes={start}-{end-1}", "If-Match":f'"{MD5}"'})
    for attempt in range(5):
        try:
            budget(0)
            with urllib.request.urlopen(req,timeout=90) as res:
                if res.status != 206 or res.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
                    raise RuntimeError("Unexpected range response")
                cursor,sha = start,hashlib.sha256()
                while buf := res.read(2<<20):
                    if cursor+len(buf)>end or os.pwrite(fd,buf,cursor)!=len(buf):
                        raise IOError("Range write failed")
                    sha.update(buf)
                    cursor += len(buf)
                if cursor != end:
                    raise IOError("Short response")
            return start,end,sha.hexdigest()
        except (OSError,TimeoutError):
            if attempt==4:
                raise
            time.sleep(2**attempt)


def acquire():
    DST.parent.mkdir(parents=True,exist_ok=True)
    tmp = DST.with_suffix(".gz.partial")
    layout = DST.parent / "range_layout.json"
    if not DST.exists():
        if layout.exists() and tmp.exists():
            prefix = json.loads(layout.read_text())["prefix_bytes"]
        else:
            prefix = tmp.stat().st_size if tmp.exists() else 0
            layout.write_text(json.dumps({"prefix_bytes":prefix,"generation":"1707137514572563"}))
        tmp.touch(exist_ok=True)
        with tmp.open("r+b") as f:
            fd=f.fileno()
            budget(max(0,SIZE-tmp.stat().st_blocks*512))
            intervals=[(a,min(SIZE,a+(64<<20))) for a in range(prefix,SIZE,64<<20)]
            known={}
            if STATE.exists():
                for line in STATE.read_text().splitlines():
                    try:
                        a,b,h=json.loads(line)
                    except ValueError:
                        continue
                    if local_hash(fd,a,b)==h:
                        known[(a,b)]=h
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool, STATE.open("a",buffering=1) as log:
                futures=[pool.submit(fetch,fd,x) for x in intervals if x not in known]
                for future in concurrent.futures.as_completed(futures):
                    print(json.dumps(future.result()),file=log)
        source = tmp
    else:
        source = DST
    if source.stat().st_size != SIZE:
        raise RuntimeError("Unexpected size")
    md5,sha=hashlib.md5(),hashlib.sha256()
    with source.open("rb") as f:
        while chunk:=f.read(8<<20):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest()!=MD5 or sha.hexdigest()!="8da056873538e3cbd1d32c5f13d03f30a4e3eb4504e6a6e1461575d6cf31bd07":
        raise RuntimeError("Provider MD5 mismatch")
    if source!=DST:
        source.rename(DST)
    for local, name in [(STATE, "navi_verified_ranges.jsonl"),(DST.parent/"range_layout.json","navi_range_layout.json")]:
        if local.is_file():
            shutil.copyfile(local, MAN/name)
    receipt=dict(url=URL,bytes=SIZE,md5=MD5,sha256=sha.hexdigest(),path=str(DST))
    out=MAN/"navi_archive.json"
    temp=out.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt,indent=2)+"\n")
    os.replace(temp,out)
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    with (LOG/"acquire.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        acquire()
