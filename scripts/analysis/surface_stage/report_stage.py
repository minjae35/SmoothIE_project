"""Persist denominators, physical limits and recovery provenance for the data gate."""
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
from navi_panel import NAV, LOG, MAN, MAPS, dump, frame_data, mk_paths
from resources import snapshot

def load(p):
    return json.loads(p.read_text())


def run():
    original=load(LOG/"navi_decision.json")
    panel=load(MAN/"navi_pair_qc.json")
    required=load(NAV/"required.json")
    p=[r for r in panel if r["bin"]==0]
    caps=[]
    for r in p:
        counts=[]
        for end in ("a","b"):
            rgb=mk_paths(r["scene"],r[end])["rgb"]
            _,_,safe,*_=frame_data(r["scene"],required[rgb]["frame"])
            y,x=np.where(safe[2::4,2::4])
            counts.append(len(np.unique(((4*y+2)//14)*24+(4*x+2)//14)))
        caps.append(min(counts))
    diag=dict(pairs=len(p),median_overlap=float(np.median([x["overlap"] for x in p])),
              median_source_foreground_fraction=float(np.median([x["source_fg_samples"][0]/84**2 for x in p])),
              median_matched_patches=float(np.median([min(x['n_ab'],x['n_ba']) for x in p])),
              median_safe_patch_upper_per_pair=float(np.median(caps)),could_reach_32_before_matching=int(sum(a>=32 for a in caps)),
              panel_multiobject_pairs=sum("multiobject" in x["scene"] for x in panel),
              official_pair_intersection=sum(x["official_pair"] for x in panel))
    dump(LOG/"panel_diagnostics.json",diag)
    usage=[json.loads(l) for l in (LOG/"memory.jsonl").read_text().splitlines()]
    final=snapshot()
    summary={k:f(x[k] for x in usage+[final]) for k,f in (("shm_free",min),("host_available",min),("cgroup_free",min),("cgroup_current",max),("workspace_free",min),("failcnt",max))}
    archive=load(MAN/"navi_archive.json")
    scripts=sorted(Path(__file__).resolve().parent.glob("*.py"))
    info=dict(python=sys.version,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ("numpy","scipy","Pillow","opencv-python-headless","torch","trimesh")},
              source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},
              navi_sha256=archive["sha256"],protocol_sha256=hashlib.sha256((MAN/"navi_protocol.json").read_bytes()).hexdigest(),
              fixed_panel_passed=original["passed"],snapshot_extrema_bytes=summary,final_memory=final,
              map_count=sum(1 for p in MAPS.rglob("*.npy")),work_dir=str(NAV))
    dump(LOG/"runtime_receipt.json",info)


if __name__=="__main__":
    run()
