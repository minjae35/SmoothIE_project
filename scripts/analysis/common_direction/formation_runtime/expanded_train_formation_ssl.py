"""Seed-zero production training after a passed locked preflight, with C-first gates."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torchvision.transforms import functional as TF

from expanded_formation_abo_lock import MAIN,OUT,read,require
from expanded_formation_baseline import monitor,quality,semantic
from expanded_formation_batches import MEAN,STD,RankBatches
from expanded_formation_cost import forecast
from expanded_formation_crop_cache import inputs
from expanded_formation_preflight import locked_inputs
from expanded_formation_ssl import FormationEncoder,fit_reference,training_risk,update


def json_write(path,value):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def checkpoint(path,net,buffers,arm,step):
    if dist.get_rank()!=0:return
    tmp=path.with_suffix(".pending")
    torch.save(dict(model=net.state_dict(),buffers=buffers,arm=arm,step=step,seed=0),tmp)
    tmp.replace(path)


@torch.inference_mode()
def anchor(net,windows,device):
    lookup,bank=inputs()
    ids=sorted(lookup)
    out=np.zeros((max(ids)+1,768),np.float32)
    net.eval()
    for j in range(0,len(ids),128):
        batch=ids[j:j+128]
        x=torch.from_numpy(bank[[lookup[i] for i in batch]]).to(device).permute(0,3,1,2).float()/255
        with torch.autocast("cuda",torch.bfloat16):
            z=net.encode(TF.normalize(x,MEAN,STD))
        out[batch]=z.cpu().numpy()
    geom=torch.from_numpy(out[np.asarray([w["slots"] for w in windows])])
    return fit_reference(geom,windows)


def main_worker():
    rank=int(os.environ["LOCAL_RANK"])
    photos=locked_inputs()
    os.environ["SMOOTHIE_FORMATION_CROPS"]="1"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    device=torch.device("cuda",rank)
    timed=[read(OUT/f"preflight_rank{r}.json") for r in (0,1)]
    windows=read(OUT/"abo_fit_windows.json")
    rows=read(MAIN/"data/manifest.json")["rows"]
    with np.load(OUT/"schedule.npz") as data:
        plan=data["photo"],data["window"]
    history={}
    remaining=dict.fromkeys(("M","S"),15360)
    ref=None
    initial_sem=None
    os.environ["FORMATION_WARMUP_STEPS"]=str((10*len(photos)+239)//240)
    init=torch.load(OUT/"seed0_init.pt",map_location="cpu",weights_only=True)
    require(init["step"]==0 and init["seed"]==0 and all(b is None for b in init["buffers"]),"Invalid initial state")
    for arm in remaining.copy():
        torch.manual_seed(0)
        net=nn.SyncBatchNorm.convert_sync_batchnorm(FormationEncoder()).to(device,memory_format=torch.channels_last)
        net.load_state_dict(init["model"],strict=True)
        ddp=DistributedDataParallel(net,device_ids=[rank])
        buffers=[None]*len(list(net.parameters()))
        if arm=="C":
            checkpoint(OUT/"initial.pt",net,buffers,arm,0)
            if rank==0:
                history[0]=monitor(net)
                initial_sem=np.load(OUT/"initial_semantic_locked.npy")
                np.savez(OUT/"C_monitor_0000.npz",**history[0])
                np.save(OUT/"C_semantic_0000.npy",initial_sem)
            dist.barrier()
        else:
            if ref is None:
                ref=torch.load(OUT/"C_fit_reference.pt",map_location="cpu",weights_only=True)
        fast=read(OUT/"benchmark.json")[arm]["apply"]
        ddp.train()
        dataset=RankBatches(photos,rows,windows,plan,rank,0,15360)
        itr=dataset.timed_loader()
        step_times=[]
        for n in range(15360):
            start=time.monotonic()
            (ix,img,ids),_=next(itr)
            require(ix==n,"Arm data order drift")
            ids=ids.tolist()
            risk=lambda z:training_risk(z,ids,windows,ref,fast=fast)
            log=update(ddp,arm,img.to(device,non_blocking=True,memory_format=torch.channels_last),120,8,buffers,n+1,risk,fast=fast)
            torch.cuda.synchronize()
            step_times.append(time.monotonic()-start)
            if rank==0:
                with (OUT/f"{arm}_updates.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=n+1,**log),allow_nan=False)+"\n")
            if (n+1)%512:continue
            checkpoint(OUT/f"{arm}.pt",net,buffers,arm,n+1)
            stop=0
            local_p90=torch.tensor(float(np.quantile(step_times,.90)),device=device)
            dist.all_reduce(local_p90,op=dist.ReduceOp.MAX)
            step_times.clear()
            if rank==0:
                remaining[arm]=15360-n-1
                for r in timed:r[arm]["p90_seconds"]=max(float(local_p90),r[arm]["p90_seconds"])
                if arm=="C":
                    history[n+1]=monitor(net)
                    panel=history[n+1]
                    np.savez(OUT/f"C_monitor_{n+1:04}.npz",**panel)
                    if not all(np.isfinite(v).all() for v in panel.values()) or panel["variance"]<=1e-8:
                        json_write(OUT/"training_decision.json",dict(status="BASELINE_UNDERTRAINED_OR_UNSTABLE",step=n+1,reason="nonfinite_or_collapsed_monitor"))
                        stop=1
                ledger=read(OUT/"production_ledger.json")
                spent=ledger["prior_gpu_hours"]+2*(time.time()-ledger["start_unix"])/3600
                pred=forecast(timed,spent,remaining)
                # Consume only the remaining portion of the C-panel reserve as those
                # measured tasks finish. Final evaluation reserve is kept throughout.
                costs=read(OUT/"ancillary_timing.json")
                finished_fraction=(n+2)/15361 if arm=="C" else 1.
                completed_monitor=costs["C_monitor_128"]["conservative_gpu_hours"]*finished_fraction
                if arm!="C":completed_monitor+=costs["semantic_224"]["conservative_gpu_hours"]+costs["C_fit_reference"]["conservative_gpu_hours"]
                pred["reserved_ancillary_gpu_hours"]=max(0.,2.-completed_monitor,pred["raw_remaining_ancillary"]-completed_monitor)
                pred["total_gpu_hours"]=spent+pred["training_gpu_hours"]+pred["reserved_ancillary_gpu_hours"]
                stop=stop or int(pred["total_gpu_hours"]>12)
                pred["decision"]="STOP_BUDGET" if stop else "CONTINUE"
                json_write(OUT/f"{arm}_budget_{n+1:04}.json",pred)
                if pred["total_gpu_hours"]>12:json_write(OUT/"training_decision.json",dict(status="STOP_BUDGET",arm=arm,step=n+1))
            flag=torch.tensor(stop,device=device)
            dist.broadcast(flag,0)
            if flag.item():
                itr.close();dist.destroy_process_group();return
            ddp.train()
        itr.close()
        if arm=="C":
            ok=0
            if rank==0:
                final=semantic(net)
                np.save(OUT/"C_semantic_15360.npy",final)
                assessment=quality(history,initial_sem,final)
                json_write(OUT/"C_quality.json",assessment)
                ok=int(assessment["passed"])
                if ok:
                    result=anchor(net,windows,device)
                    torch.save(result,OUT/"C_fit_reference.pt")
                else:
                    json_write(OUT/"training_decision.json",dict(status="BASELINE_UNDERTRAINED_OR_UNSTABLE",arm=arm,step=15360))
            flag=torch.tensor(ok,device=device)
            dist.broadcast(flag,0)
            if not flag.item():
                dist.destroy_process_group();return
        del ddp,net,buffers
        torch.cuda.empty_cache()
    if rank==0:json_write(OUT/"training_decision.json",dict(status="TRAINING_COMPLETE",step=15360))
    dist.destroy_process_group()


def launch():
    locked_inputs()
    ledger=read(OUT/"gpu_ledger.json")
    gate=read(OUT/"baseline_decision.json")
    auth=read(OUT/"comparison.json")
    require(auth["exploratory_comparison"] and __import__("hashlib").sha256((OUT/"baseline_decision.json").read_bytes()).hexdigest()==auth["baseline_decision_sha256"],"Historical baseline judgment changed")
    bench=read(OUT/"benchmark_ledger.json")
    require(bench["exit"]==0 and set(read(OUT/"benchmark.json"))=={"M","S"},"Missing paired benchmark")
    prior=read(OUT/"run_status.json")["total_gpu_hours"]+bench["gpu_hours"]
    require(ledger["status"]=="timed" and ledger["gpu_hours"]<=.5,"Preflight did not pass")
    projection=forecast([read(OUT/f"preflight_rank{r}.json") for r in (0,1)],prior,{"M":15360,"S":15360})
    json_write(OUT/"budget_gate.json",projection)
    require(projection["decision"]!="HOLD_COMPUTE","Full comparison exceeds 12 GPU-hours")
    path=OUT/"production_ledger.json"
    start=time.time()
    entry=dict(prior_gpu_hours=prior,start_unix=start,status="reserved",devices=2)
    with path.open("x") as f:json.dump(entry,f)
    os.environ["SMOOTHIE_FORMATION_PHASE"]="train"
    process=subprocess.Popen([sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=2",__file__,"--worker"],
                             start_new_session=True)
    # Actual deadline remains independent of estimated speed and every worker.
    try:
        costs=read(OUT/"ancillary_timing.json")
        training_side=sum(costs[k]["conservative_gpu_hours"] for k in ("C_monitor_128","semantic_224","C_fit_reference"))
        final_eval_reserve=max(0.,projection["reserved_ancillary_gpu_hours"]-training_side)
        code=process.wait(timeout=max(.1,(12-prior-final_eval_reserve)*1800-8))
        entry["status"]="finished" if code==0 else "failed"
    except subprocess.TimeoutExpired:
        entry["status"]="STOP_BUDGET"
    finally:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGKILL);process.wait()
        entry["gpu_hours"]=2*(time.time()-start)/3600
        json_write(path,entry)
    require(entry["status"]=="finished","Training process stopped: "+entry["status"])


if __name__=="__main__":
    main_worker() if sys.argv[1:]==["--worker"] else launch()
