"""CPU-only analysis of sealed Formation SSL development features."""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from formation_abo_lock import OUT, MAIN, read, require, sha
from eval_formation_ssl import ARMS, DEST, abo_panels, check_contract
from eval_smooth_representation_main import AN, dump, family_flags, pose, prediction, action, LOW, HIGH
from cache_anchor_motion import local_distances, within_family_variance
from readout_data import list_sequences
from formation_retrieval import object_results, compare
from formation_geometry import blocks, ci, score_banks, summary, difference
from formation_statistics import spectrum, semantic_scores, paired_family, joint_development_power


def program():
    check_contract()
    require(read(OUT/"evaluation_ledger.json")["status"]=="finished","Incomplete feature extraction")
    for name,digest in read(DEST/"feature_receipt.json").items():
        require(sha(DEST/name)==digest,"Embedding hash mismatch")
    rows,pairs,windows,plan,_,_,_,_,mon,mkeys=abo_panels()
    ref=torch.load(OUT/"C_fit_reference.pt",map_location="cpu",weights_only=True)
    fit={k:ref[k].numpy() for k in ("cap","scale")}
    mk={k:i for i,k in enumerate(mkeys)}
    idx=[[mk[w["spin_id"],v] for v in w["slots"]] for w in mon]
    with np.load(DEST/"C_monitor_abo.npz") as f:
        m={f"C/{k}":f[k][idx] for k in ("clean","light")}
    monitor,valid,native=score_banks(m,"C/clean",[w["family"] for w in mon],fit)
    mdelta=difference(monitor["C/light"],monitor["C/clean"])
    dump(DEST/"lighting_monitor.json",dict(conditions=summary(monitor),light_minus_clean=mdelta,validity=valid,own_valid_points=native))
    idx={r["spin_id"]:i for i,r in enumerate(rows)}
    win_ix=np.array([[idx[w["spin_id"]]*72+a for a in w["slots"][:5]] for w in windows])
    with np.load(AN/"abo2000_multiview_diagnosis/features.npz") as f:
        labels,ref_labels,fit_ids,dev_ids=(f[k] for k in ("dev_labels","fit_labels","fit_ids","dev_ids"))
    qlock=read(AN/"instance_aware/multiview_lock.json")["eval"]
    assert list(dev_ids)==[r["family"] for r in qlock]
    disallowed=read(MAIN/"gallery_independence.json")["graphs"]["reviewed"]["connected_reference_families"]
    keep=~np.isin(fit_ids,disallowed)
    require((~keep).sum()==118,"Reviewed gallery drift")
    hg=read(AN/"instance_aware/hmdb51_lock.json")
    rr=[dict(session=s["session"],category=s["category"],object_id=s["object_id"]) for s in list_sequences() for p in s["paths"]]
    raw={}
    banks={}
    retrieval={k:{} for k in ("clean","light")}
    predictions={}
    clean={}
    for a in ARMS:
        with np.load(DEST/(a+"_abo.npz")) as f:
            z=f["dev"]
            clean[a]=z
            banks[a+"/clean"]=z.reshape(-1,768)[win_ix]
            banks[a+"/light"]=f["light"].reshape(-1,768)[win_ix]
            banks[a+"/shifted"]=f["shifted"]
            q=np.stack([z[idx[r["spin_id"]],r["views"]] for r in qlock])
            flags=family_flags(labels,ref_labels,f["means"],q)
            reviewed=family_flags(labels,ref_labels[keep],f["means"][keep],q)
        tab={(r["spin_id"],j):z[i,j].astype(float) for i,r in enumerate(rows) for j in range(72)}
        dist=local_distances(tab,rows,pairs,LOW,HIGH)
        within=within_family_variance(tab,rows)
        raw[a]=dict(category=flags["category"],nearest=flags["nearest"],reviewed_category=reviewed["category"],
                    reviewed_nearest=reviewed["nearest"],viewpoint_mae=pose(rows,z),d90=[dist[r["family"]]["d90"] for r in rows],
                    historical_small_pair_d5=[dist[r["family"]]["d5"] for r in rows],
                    within=[within[r["family"]] for r in rows],hmdb=action(np.load(DEST/(a+"_video.npy"))))
        predictions[a]=prediction(z,plan)
        with np.load(DEST/(a+"_retrieval.npz")) as f:
            for tag in retrieval:
                retrieval[tag][a]=object_results(rr,f["clean"],f[tag])
    dump(DEST/"per_unit.json",dict(raw=raw,retrieval=retrieval,predictability=predictions,families=[r["family"] for r in rows],
                                    recognition_ids=list(dev_ids),hmdb_lock_sha=sha(AN/"instance_aware/hmdb51_lock.json")))
    rec={k:compare(v) for k,v in retrieval.items()}
    dump(DEST/"retrieval.json",rec)
    power=read(OUT/"evaluation_readiness.json")
    dump(DEST/"development_power.json",joint_development_power(retrieval["clean"],
        power["paired_sd_historical_single_contrast"],power["historical_sd_upper95"]))
    outcomes,valid,native=score_banks(banks,"C/clean",[w["family"] for w in windows],fit)
    geom={}
    for cond in ("clean","shifted","light","equal_clean_light"):
        def series(a):
            if cond!="equal_clean_light":return outcomes[a+"/"+cond]
            left,right=outcomes[a+"/clean"],outcomes[a+"/light"]
            return {key:.5*(v+right[key]) for key,v in left.items()}
        geom[cond]=dict(arms={a:{k:ci(v) for k,v in series(a).items()} for a in ARMS},
                        contrasts={"S_minus_"+a:difference(series("S"),series(a)) for a in ("C","M")})
    dump(DEST/"geometry.json",dict(geometry=geom,validity=valid,own_valid_points=native))
    groups=[np.flatnonzero(labels==c) for c in np.unique(labels)]
    functional={k:semantic_scores({a:raw[a][k] for a in ARMS},hg["eval"] if k=="hmdb" else groups,k=="hmdb")
                for k in ("category","nearest","reviewed_category","reviewed_nearest","hmdb")}
    functional["hmdb_cross_class_source_tokens_in_both_subsets"]=len({r["source"] for r in hg["fit"]}&{r["source"] for r in hg["eval"]})
    dump(DEST/"functional.json",functional)
    def paired_metric(arr):
        return dict(by_arm={a:paired_family(v) for a,v in arr.items()},contrasts={
            "S_minus_"+a:paired_family(np.asarray(arr["S"])-arr[a]) for a in ("C","M")})
    auxiliary={tag:paired_metric({a:raw[a][tag] for a in ARMS}) for tag in ("viewpoint_mae","historical_small_pair_d5")}
    auxiliary["predictability"]={}
    for mode in predictions["C"]:
        d={}
        for key in ("q_top1","copy_top1","q_error","copy_error","gain","error_gain_over_copy"):
            arr={}
            for a in ARMS:
                cond=predictions[a][mode]
                arr[a]=np.array(cond["copy_error"])-cond["q_error"] if key=="error_gain_over_copy" else cond[key]
            d[key]=paired_metric(arr)
        auxiliary["predictability"][mode]=d
    dump(DEST/"auxiliary.json",auxiliary)
    group,counts=blocks([r["family"] for r in rows])
    preserve={}
    for a in ARMS:
        # counts are in lexical family order, while z/rows are in registered query order.
        ordered=counts[:,group]
        specpath=DEST/(a+"_spectrum.npy")
        if not specpath.exists():
            spec=spectrum(clean[a],ordered)
            tmp=specpath.with_suffix(".pending")
            with tmp.open("wb") as f:np.save(f,spec)
            tmp.replace(specpath)
        spec=np.load(specpath)
        require(spec.shape==(10001,2),"Incomplete spectrum")
        preserve[a]=dict(rank=spec[:,0],variance=spec[:,1],within=ordered@raw[a]["within"]/len(rows),d90=ordered@raw[a]["d90"]/len(rows))
    ratios={a:{k:ci(v/preserve["C"][k]) for k,v in preserve[a].items()} for a in ("M","S")}
    dump(DEST/"preservation.json",dict(by_arm=summary(preserve),ratios_to_C=ratios))
    gn=geom["clean"]["contrasts"]["S_minus_C"]
    valid_direction=all(gn[k]["point"] is not None and gn[k]["point"]<0 and native["S/clean"][k] is not None and
                        native["C/clean"][k] is not None and native["S/clean"][k]<native["C/clean"][k] for k in ("d5","paired","jerk"))
    clean_gates=dict(retrieval=all(x["point"]>.005 for x in rec["clean"]["mAP"]["contrasts"].values()),
                     geometry=valid_direction,structure=all(ratios["S"][k]["point"] is not None and ratios["S"][k]["point"]>=.90 for k in preserve["C"])
                     and ratios["S"]["d90"]["point"]<=1.10,
                     function=all(functional[k]["contrasts"]["S_minus_C"]["point"]>=-.01 for k in ("category","nearest","hmdb")))
    extra=dict(vulnerability=mdelta["risk"]["ci95"] is not None and mdelta["risk"]["ci95"][0]>0,
               risk=all(v["risk"]["point"] is not None and v["risk"]["point"]<0 for v in geom["light"]["contrasts"].values()),
               retrieval=all(x["point"]>0 for x in rec["light"]["mAP"]["contrasts"].values()))
    updates=[json.loads(v) for v in (OUT/"S_updates.jsonl").read_text().splitlines()]
    sel=Counter(r["selection"] for r in updates);modes=Counter(r["mode"] for r in updates)
    result=dict(clean_gates=clean_gates,clean_development_support=all(clean_gates.values()),additional_gates=extra,
                eligible_to_request_more_investment=all(clean_gates.values()) and all(extra.values()),
                independent_status="DEVELOPMENT_ONLY",selection_counts=dict(sel),mode_counts=dict(modes),
                both_observations_selected=all(sel[k]>0 for k in (0,1)))
    dump(DEST/"decision.json",result)


if __name__=="__main__":
    with threadpool_limits(4):
        program()
