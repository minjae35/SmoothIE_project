"""One real dual-GPU v3 timing pass. Run only after sealing both dataset locks.

Launch via this script, not torchrun. The parent charges both allocated devices
including startup/teardown and kills the process group before the preflight ceiling.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from expanded_formation_abo_lock import MAIN, OUT, read, require, sha
from expanded_formation_batches import RankBatches
from expanded_formation_ssl import FormationEncoder, geometry, update
from expanded_formation_progress import progress


def locked_inputs():
    lock = read(OUT/"data_lock.json")
    require(lock["status"] == "LOCKED", "ImageNet, ABO and protected intersections must be locked first")
    for name,digest in lock["files"].items():
        require(sha(OUT/name) == digest, f"Locked input changed: {name}")
    for name,digest in lock.get("code_sha256",{}).items():
        require(sha(Path(__file__).parent/name)==digest,f"Locked implementation changed: {name}")
    photos = read(OUT/"imagenet_fit.json")
    require(len(photos)==len(set(photos))==lock["active_fit"],"Incorrect ImageNet fit paths")
    return photos


def worker():
    photos = locked_inputs()
    os.environ["SMOOTHIE_FORMATION_CROPS"] = "1"
    os.environ["SMOOTHIE_FORMATION_PHASE"] = "preflight"
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda",rank)
    require(dist.get_world_size()==2 and "4090" in torch.cuda.get_device_name(rank),"Requires two RTX 4090")
    available,_ = torch.cuda.mem_get_info(device)
    windows = read(OUT/"abo_fit_windows.json")
    rows = read(MAIN/"data/manifest.json")["rows"]
    with np.load(OUT/"schedule.npz") as plan:
        schedule = plan["photo"],plan["window"]
    result = {}
    for arm in ("C","M","S"):
        torch.manual_seed(0)
        net = DistributedDataParallel(nn.SyncBatchNorm.convert_sync_batchnorm(FormationEncoder()).to(device,memory_format=torch.channels_last),
                                      device_ids=[rank],broadcast_buffers=True)
        buffers = [None]*len(list(net.parameters()))
        dataset = RankBatches(photos,rows,windows,schedule,rank,0,120)
        itr = dataset.timed_loader()
        torch.cuda.reset_peak_memory_stats(device)
        elapsed,waits,local_waits,logs = [],[],[],[]
        sampled_from = None
        for n in range(120):
            dist.barrier()
            torch.cuda.synchronize()
            if n == 20:
                sampled_from = time.time()
            start = time.monotonic()
            (step,images,indices),data_time = next(itr)
            require(step==n and len(images)==320,"Incorrect rank batch")
            ids = [windows[int(i)]["id"] for i in indices]
            weights = torch.tensor([windows[int(i)]["weight"] for i in indices],device=device)
            # Disposable fit-only reference from this batch's original observation.
            # Captured detached on the shared forward, no extra encoder pass.
            ref = []
            def risk(z):
                from expanded_formation_ssl import angle_of
                if not ref:
                    with torch.no_grad():
                        a,v = angle_of(z[:,2]-z[:,0],z[:,4]-z[:,2])
                        unit = geometry(z,weights,ids,a,v).abs().clamp_min(1e-6)
                        ref.extend((a,v,unit))
                a,v,unit = ref
                return (geometry(z,weights,ids,a,v)/unit).relu().mean()
            log = update(net,arm,images.to(device,non_blocking=True,memory_format=torch.channels_last),120,8,buffers,n+1,risk)
            torch.cuda.synchronize()
            timing = torch.tensor([time.monotonic()-start,data_time],device=device,dtype=torch.float64)
            dist.all_reduce(timing,op=dist.ReduceOp.MAX)
            step_seconds, wait_seconds = timing.tolist()
            progress("Preflight",arm,n+1,120,log,wait_seconds)
            if n>=20:
                elapsed.append(step_seconds)
                waits.append(wait_seconds)
                local_waits.append(data_time)
            logs.append(log)
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        result[arm] = dict(start_free=available,peak_allocated=allocated,peak_reserved=reserved,
                           p50_seconds=float(np.median(elapsed)),p90_seconds=float(np.quantile(elapsed,.9)),
                           data_wait_p50=float(np.median(waits)),data_wait_p90=float(np.quantile(waits,.9)),
                           rank_data_wait_p90=float(np.quantile(local_waits,.9)),
                           slowest_rank_wait_fraction=sum(waits)/sum(elapsed),
                           sample_wall_time_unix=[sampled_from,time.time()],logs=logs)
        (OUT/f"preflight_rank{rank}.json").write_text(json.dumps(result)+"\n")
        require(reserved<=.90*available,"VRAM safety margin missed")
        if arm in ("M","S"):
            require(any(r["r0"]>0 for r in logs) and any(r["r1"]>0 for r in logs),"Inactive A+B risk")
        if arm=="S":
            require(any(r["mode"]=="matched" and r["mean_step"]>0 for r in logs),"No matched update")
        itr.close()
        del itr,net,buffers
        torch.cuda.empty_cache()
    if rank==0:
        from expanded_formation_cost import calibrate
        extra=calibrate(device)
        (OUT/"ancillary_timing.json").write_text(json.dumps(extra,indent=2)+"\n")
    dist.barrier()
    dist.destroy_process_group()


def launch():
    locked_inputs()
    path = OUT/"gpu_ledger.json"
    # Exclusive creation prevents concurrent/repeated timing runs from resetting the cap.
    entry = dict(phase="preflight",devices=2,status="reserved",reserved_gpu_hours=.5)
    with path.open("x") as file:
        json.dump(entry,file)
    start = time.monotonic()
    child = subprocess.Popen([sys.executable,"-m","torch.distributed.run","--standalone",
                              "--nproc_per_node=2",__file__,"--worker"],start_new_session=True)
    try:
        code = child.wait(timeout=max(.1,895-(time.monotonic()-start)))
        status = "timed" if code==0 else "failed"
    except subprocess.TimeoutExpired:
        status = "preflight_time_limit"
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGKILL)
            child.wait()
        entry.update(status=locals().get("status","interrupted"),gpu_hours=2*(time.monotonic()-start)/3600)
        path.write_text(json.dumps(entry,indent=2)+"\n")
    if status!="timed":
        raise SystemExit(status)


if __name__=="__main__":
    worker() if sys.argv[1:]==["--worker"] else launch()
