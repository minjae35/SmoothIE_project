"""Encode the registered development panels once after all three v3 endpoints pass."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torchvision.transforms import functional as TF

from expanded_formation_abo_lock import OUT, MAIN, ROOT, read, require, sha
from expanded_formation_batches import MEAN, STD
from expanded_formation_preflight import locked_inputs
from expanded_formation_ssl import FormationEncoder
from eval_smooth_representation_main import AN, dump, prepare_readout, unit
from readout_data import list_sequences
from analyze_core50_trajectory import load_frame
from eval_instance_aware_hmdb51 import grab, load_train, VIDEO_ROOT
from pilot_whole_partial import official_crop
from smoothie.data.core50 import assert_development, development_protocol
from smoothie.data.abo import ROI_AZIMUTHS

DEST = OUT / "evaluation"
PHASE = os.environ.get("FORMATION_EVAL_PHASE","baseline")
ARMS = ("Random","C") if PHASE=="baseline" else ("M","S")
from tqdm import tqdm


def abo_panels():
    rows, pairs, windows, plan = prepare_readout()
    squares = {r["spin_id"]:r["square"] for r in read(ROOT/"outputs/smoothie_train/pair_catalog.json")["spins"]}
    manifest = read(MAIN/"data/manifest.json")
    monitor = []
    for w in manifest["windows"]:
        slots = [manifest["rows"][i] for i in w["slots"]]
        if slots[2]["role"] != "monitor":
            continue
        require(all(r["role"] == "monitor" and r["source"] == "spin" and r["spin"] == slots[2]["spin"] for r in slots), "Mixed monitor geometry window")
        if ROI_AZIMUTHS.isdisjoint(r["az"] for r in slots):
            monitor.append(dict(spin_id=slots[2]["spin"], family=slots[2]["family"], slots=[r["az"] for r in slots]))
    with np.load(AN/"frozen_invertible_pilot/fit_features.npz") as z:
        ref = list(zip(z["spins"].tolist(), z["az"].tolist()))
        ends = z["ends"]
    require(len(ref)==68602 and len(ends)==1093, "Gallery drift")
    square_split = read(ROOT/"outputs/abo_prep/split.json")["groups"]
    allowed = {s for group in square_split if group["split"]=="train" for s in group["spin_ids"]}
    dev = [(r["spin_id"], a) for r in rows for a in range(72)]
    monitor_keys = sorted({(w["spin_id"], a) for w in monitor for a in w["slots"]})
    require(all(s in allowed and s in squares for s,_ in ref+dev+monitor_keys), "Outside development-accessible ABO")
    return rows,pairs,windows,plan,squares,ref,ends,dev,monitor,monitor_keys


def shifted_window(clean, number):
    rng = np.random.default_rng(number)
    side = clean.shape[-1]
    size = round(side*rng.uniform(.85,1))
    x,y = rng.integers(side-size+1,size=2)
    placed = torch.ones_like(clean)
    placed[:,:,y:y+size,x:x+size] = TF.resize(clean,[size,size],antialias=True)
    brightness, contrast = rng.uniform(.75,1.25,2)
    return ((placed*brightness-.5)*contrast+.5).clamp(0,1)


def pixels(images):
    return torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255


@torch.inference_mode()
def extract():
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    models = {}
    for arm in ARMS:
        ckpt = torch.load(OUT/(arm+".pt"), map_location="cpu", weights_only=True)
        require((ckpt["arm"],ckpt["step"],ckpt["seed"])==(("C",0,0) if arm=="Random" else (arm,15360,0)),"Incomplete endpoint")
        model = FormationEncoder()
        model.load_state_dict(ckpt["model"])
        models[arm] = model.to("cuda",memory_format=torch.channels_last).eval()
        del ckpt

    def encode(batch, arms):
        require(batch.shape[1:]==(3,224,224),"Readout resolution drift")
        rgb = TF.normalize(batch.cuda().contiguous(memory_format=torch.channels_last),MEAN,STD)
        with torch.autocast("cuda",torch.bfloat16):
            return {a:models[a].encode(rgb).cpu().numpy() for a in arms}

    if PHASE=="baseline":
        from expanded_train_formation_ssl import anchor
        fit=anchor(models["C"],read(OUT/"abo_fit_windows.json"),torch.device("cuda:0"))
        torch.save(fit,OUT/"C_fit_reference.pt")
    rows,_,windows,_,sq,ref,ends,dev,monitor,mkeys = abo_panels()
    keys = list(dict.fromkeys(ref+dev+mkeys))
    dev_idx = {k:i for i,k in enumerate(dev)}
    mon_idx = {k:i for i,k in enumerate(mkeys)}
    lookup = {k:i for i,k in enumerate(keys)}
    def crop(key):
        s,az=key
        return official_crop(s,az,sq[s])
    light = torch.linspace(.45,1,224).view(1,1,1,224)
    def arrays(n, arms=ARMS):
        return {a:np.empty((n,768),np.float32) for a in arms}
    def write(bank, indices, batches):
        for arm,v in batches.items():
            bank[arm][indices] = v

    with ThreadPoolExecutor(8) as pool:
        clean = arrays(len(keys))
        dev_light = arrays(len(dev))
        mon_light = arrays(len(mkeys),["C"])
        # Retain just the small dev panel for the pre-specified window-shared transforms.
        raw_dev = np.empty((len(dev),224,224,3),np.uint8)
        for i in tqdm(range(0,len(keys),128),desc="ABO",mininterval=5):
            ks = keys[i:i+128]
            raw = list(pool.map(crop,ks))
            x = pixels(raw)
            write(clean,slice(i,i+len(x)),encode(x,ARMS))
            for bank,where,arms in [(dev_light,dev_idx,ARMS),(mon_light,mon_idx,["C"])]:
                ix = [j for j,k in enumerate(ks) if k in where]
                if ix and all(a in models for a in arms):
                    write(bank,[where[ks[j]] for j in ix],encode(x[ix]*light,arms))
                    if where is dev_idx:
                        for j in ix:
                            raw_dev[where[ks[j]]] = raw[j]
        win_indices = [[dev_idx[w["spin_id"],a] for a in w["slots"][:5]] for w in windows]
        shifted = arrays(len(windows)*5)
        for start in range(0,len(windows),20):
            ix = win_indices[start:start+20]
            batch = torch.cat([shifted_window(pixels(raw_dev[ids]),start+j) for j,ids in enumerate(ix)])
            write(shifted,slice(5*start,5*start+len(batch)),encode(batch,ARMS))
        del raw_dev
        for arm in ARMS:
            references=clean[arm][[lookup[k] for k in ref]]
            means=unit(np.stack([references[a:b].mean(0) for a,b in zip([0,*ends[:-1]],ends)]))
            np.savez(DEST/(arm+"_abo.npz"),dev=clean[arm][[lookup[k] for k in dev]].reshape(64,72,768),
                     light=dev_light[arm].reshape(64,72,768), shifted=shifted[arm].reshape(-1,5,768), means=means)
        if PHASE=="baseline":np.savez(DEST/"C_monitor_abo.npz",clean=clean["C"][[lookup[k] for k in mkeys]],light=mon_light["C"])
        del clean,dev_light,shifted,references
        assert_development(development_protocol())
        core=[(s["session"],p) for s in list_sequences() for p in s["paths"]]
        require(len(core)==13491,"CORe50 cohort drift")
        cc=arrays(len(core))
        ll=arrays(len(core))
        for i in tqdm(range(0,len(core),128),desc="CORe50",mininterval=5):
            rr=core[i:i+128]
            x=pixels(list(pool.map(load_frame,[p for _,p in rr])))
            write(cc,slice(i,i+len(rr)),encode(x,ARMS))
            ix=[j for j,(ss,_) in enumerate(rr) if ss!=2]
            for arm in ARMS:
                ll[arm][i:i+len(rr)]=cc[arm][i:i+len(rr)]
            if ix:
                write(ll,np.asarray(ix)+i,encode(x[ix]*light,ARMS))
        for arm in ARMS:
            np.savez(DEST/(arm+"_retrieval.npz"),clean=cc[arm],light=ll[arm])
        hm=read(AN/"instance_aware/hmdb51_lock.json")
        group = lambda r: (r["class"],r["source"])
        require(not ({group(r) for r in hm["fit"]}&{group(r) for r in hm["eval"]}),"Shared within-class HMDB source")
        eligible = {(r["class"],r["filename"]):r["source"] for r in load_train()}
        require(all(eligible.get((r["class"],r["filename"]))==r["source"] for r in hm["fit"]+hm["eval"]), "Unregistered clip")
        paths=[str(VIDEO_ROOT/r["class"]/r["filename"]) for r in hm["fit"]+hm["eval"]]
        video=arrays(8*len(paths))
        for i in tqdm(range(0,len(paths),8),desc="HMDB51",mininterval=5):
            clips=list(pool.map(grab,paths[i:i+8]))
            require(all(c is not None and len(c)==8 for _,c,_ in clips),"Unreadable locked HMDB51 clip")
            x=pixels(np.concatenate([c for _,c,_ in clips]))
            write(video,slice(8*i,8*i+len(x)),encode(x,ARMS))
        for arm in ARMS:
            np.save(DEST/(arm+"_video.npy"),video[arm])
    dump(DEST/("feature_receipt_"+PHASE+".json"),{p.name:sha(p) for p in sorted(DEST.iterdir()) if p.suffix in (".npy",".npz") and (p.name.split("_")[0] in ARMS)})


def check_contract():
    contract=read(OUT/"development_readout_lock.json")
    require(all(sha(ROOT/p)==h for p,h in contract["files"].items()),"Development readout changed")


def launch():
    locked_inputs()
    check_contract()
    if PHASE=="baseline":
        spent=read(OUT/"protocol.json")["prior"]
        path=OUT/"baseline_ledger.json"
        ceiling=12-4.17-1.0
    else:
        require(read(OUT/"comparison.json")["exploratory_comparison"] and read(OUT/"training_decision.json")["status"]=="TRAINING_COMPLETE","Missing qualified endpoints")
        prod=read(OUT/"production_ledger.json")
        require(prod["status"]=="finished","Unsettled training costs")
        spent=prod["prior_gpu_hours"]+prod["gpu_hours"]
        path=OUT/"evaluation_ledger.json"
        ceiling=12
    require(spent<ceiling,"Insufficient remaining budget")
    DEST.mkdir(exist_ok=True)
    start=time.monotonic()
    entry=dict(prior_gpu_hours=spent,devices=1,status="reserved")
    with path.open("x") as f:json.dump(entry,f)
    proc=subprocess.Popen([sys.executable,__file__,"--features"],start_new_session=True)
    try:
        code=proc.wait(timeout=max(.1,(ceiling-spent)*3600-8))
        entry["status"]="finished" if code==0 else "failed"
    except subprocess.TimeoutExpired:
        entry["status"]="STOP_BUDGET"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
        entry["gpu_hours"]=(time.monotonic()-start)/3600
        dump(path,entry)
    require(entry["status"]=="finished","Incomplete development features")


if __name__=="__main__":
    extract() if sys.argv[1:]==["--features"] else launch()
