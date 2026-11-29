"""Restore only the final 1,152 original assets and their validated shards.

Reads existing, persistent manifests. Published SHAs are checked on every GLB.
If a regenerated shard differs from its retained SHA, render_asset stops.
"""
import concurrent.futures as cf
import json
import os
from common import MANIFEST,WORK,CACHE,budget
from catalog import gate
from objaverse_sources import fetch
from build_shards import pin
from render import render_asset

def fetch_row(r):
    return fetch(dict(path=r['path'],size=r['size'],lfs={'oid':r['sha256']}))

def run():
    gate()
    WORK.mkdir(parents=True,exist_ok=True)
    rows=json.loads((MANIFEST/'assets.json').read_text())['assets']
    old={r['uid']:r for r in json.loads((MANIFEST/'shard_index.json').read_text())}
    assert len(old)==len(rows)==1152
    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch_row,rows))
    cpus=sorted(os.sched_getaffinity(0))
    with cf.ProcessPoolExecutor(24,initializer=pin,initargs=(cpus,)) as pool:
        for r in pool.map(render_asset,rows):
            if r['sha256']!=old[r['uid']]['sha256']:raise ValueError(r['uid'])
if __name__=='__main__':run()
