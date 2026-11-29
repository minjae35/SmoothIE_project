"""Summarize an expanded Formation run without changing its historic comparator."""
import json
from pathlib import Path

import numpy as np

from formation_abo_lock import OUT as V3, read, require, sha
from formation_baseline import interval

OUT=V3.parent/"formation_ssl_15360"


def summarize():
    prod=read(OUT/"production_ledger.json")
    require(prod["status"]!="reserved","Training allocation still active")
    decision=read(OUT/"training_decision.json") if (OUT/"training_decision.json").exists() else {"status":prod["status"]}
    lock=read(OUT/"data_lock.json")
    steps={}
    for arm in "CMS":
        f=OUT/f"{arm}_updates.jsonl"
        updates=[json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []
        require([r["step"] for r in updates]==list(range(1,len(updates)+1)),f"{arm} has a gap or duplicate step")
        steps[arm]=len(updates)
        if arm=="C":
            c=updates
    warm=lock["warmup_steps"]
    trace=[dict(step=r["step"],lr=r["lr"],relative_update_norm=r["relative_update_norm"],parameter_norm=r["parameter_norm"])
           for r in c if "relative_update_norm" in r and r["step"]<=warm+512]
    panel={}
    for path in sorted(OUT.glob("C_monitor_*.npz")):
        with np.load(path) as z:
            panel[int(path.stem.split("_")[-1])]={k:float(z[k].mean()) for k in z.files}
    budget=dict(prior=prod["prior_gpu_hours"],production=prod["gpu_hours"],evaluation=0.)
    quality=read(OUT/"C_quality.json") if (OUT/"C_quality.json").exists() else None
    extra=None
    if quality:
        final=np.load(OUT/"C_semantic_15360.npy")
        old=np.load(V3/"C_semantic_6144.npy")
        extra=dict(new_minus_previous_C=float((final-old).mean()),paired_class_ci95=interval(final-old),roles="exposed development check")
    evaluation=None
    if decision["status"]=="TRAINING_COMPLETE":
        evaluation=read(OUT/"evaluation/decision.json")
        ledger=read(OUT/"evaluation_ledger.json")
        require(ledger["status"]=="finished","Evaluation not settled")
        budget["evaluation"]=ledger["gpu_hours"]
    status=dict(status=decision["status"],steps=steps,cumulative_gpu_hours=sum(budget.values()),phase_gpu_hours=budget,
                warmup_steps=warm,early_update_trace=trace,monitor_by_step=panel,primary_C_gate=quality,
                semantic_previous_endpoint=extra,three_arm_evaluation=evaluation,status_of_independent_evidence="DEVELOPMENT_ONLY",
                data_lock_sha256=sha(OUT/"data_lock.json"))
    target=OUT/"run_status.json"
    tmp=target.with_suffix(".pending")
    tmp.write_text(json.dumps(status,indent=2,allow_nan=False)+"\n")
    tmp.replace(target)
    print(decision,steps,status["cumulative_gpu_hours"])

if __name__=="__main__":
    summarize()
