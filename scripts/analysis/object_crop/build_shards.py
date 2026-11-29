"""Consume accepted hash-ordered objects as intake finishes; one atomic shard per object."""
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import time
from common import OUT,MANIFEST,budget,dump
from catalog import gate
from navi_panel import MAN
from render import render_asset

def pin(cpus):
    i=mp.current_process()._identity[-1]-1
    os.sched_setaffinity(0,{cpus[i%len(cpus)]})

def run():
    gate()
    catalogue={r['uid']:r for r in json.loads((MAN/'objaverse_candidates.json').read_text())['rows']}
    cores=sorted(os.sched_getaffinity(0))
    # Prefer different physical cores; each independent worker handles one object.
    physical={}
    for c in cores:
        p=f'/sys/devices/system/cpu/cpu{c}/topology'
        key=(open(p+'/physical_package_id').read().strip(),open(p+'/core_id').read().strip())
        physical.setdefault(key,c)
    cpus=list(physical.values())
    workers=int(os.getenv('SMOOTHIE_RENDER_WORKERS','32'))
    submitted=set();futures={};done=[];start=time.monotonic()
    intake=MANIFEST/'asset_intake.jsonl'
    with cf.ProcessPoolExecutor(workers,initializer=pin,initargs=(cpus,)) as pool:
        while len(done)<1152:
            if intake.exists():
                rows=[]
                for l in intake.read_text().splitlines():
                    try:r=json.loads(l)
                    except json.JSONDecodeError:continue
                    if r['status']=='accepted':rows.append(r)
                for i,r in enumerate(rows):
                    if len(futures)>=workers*2:break
                    uid=r['uid']
                    if uid in submitted:continue
                    row=dict(catalogue[uid],split='train' if i<1024 else 'dev')
                    futures[pool.submit(render_asset,row)]=uid;submitted.add(uid)
            ready,_=cf.wait(futures,timeout=2,return_when=cf.FIRST_COMPLETED) if futures else ([],[])
            if not futures:time.sleep(2)
            for f in ready:
                uid=futures.pop(f)
                try:done.append(f.result())
                except Exception as e:raise RuntimeError(f"shard {uid} failed") from e
            if ready and (len(done)<=3 or len(done)%20==0):
                print('complete',len(done),'active',len(futures),'elapsed_s',round(time.monotonic()-start),flush=True)
            if ready:budget(0)
    dump(MANIFEST/'shard_index.json',sorted(done,key=lambda r:r['uid']))
    print('finished',len(done),flush=True)
if __name__=='__main__':run()
