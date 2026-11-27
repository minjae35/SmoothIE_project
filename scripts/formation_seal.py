"""Verify active ImageNet RGB and the approved metadata substitute before GPU allocation."""
from collections import Counter
import hashlib
import zlib

from formation_abo_lock import MAIN,ROOT,OUT,sha,read,require
from formation_crop_cache import FOLDER,file_sha
from formation_id_subset import STAGE,TRAIN,SEED,ICUB,protected_hashes,write
from formation_protection import load_metadata


def seal():
    old=read(OUT/"data_lock.json")
    require(old["status"]=="HOLD_DATA","Unexpected or already locked cohort")
    receipts=read(STAGE/"receipt.json")
    roles=read(STAGE/"roles.json")
    for name,digest in receipts["files"].items():
        require(sha(STAGE/name)==digest,"ImageNet receipt mismatch")
    aro=read(OUT/"abo_provider_check.json")
    sig=read(OUT/"abo_test_etag_semantics.json")
    family=read(OUT/"abo_families_check.json")
    require(sig["test_count"]==87120==sig["singlepart_hex_tags"] and
            set(sig["encryption"])<={"plaintext","AES256"} and
            sig["header_receipts_sha256"]==sha(OUT/"abo_test_header_receipts.tsv"),"Incomplete ETag verification")
    meta=read(OUT/"abo_provider_metadata.json")
    require(sha(OUT/"abo_provider_metadata.json")==aro["provider_metadata_sha"]==sig["metadata_sha256"],"ETag inventory changed")
    require(aro["fit_test_etag_size_overlap"]==0 and aro["identity_overlap"]==0 and
            aro["fit_tags_matched_local_md5"]==39623,"ABO content check failed")
    require(not any(family["fit_test"].values()) and not any(family["fit_monitor"].values()) and
            family["fit_missing_listing"]==family["test_missing_listing"]==0,"ABO family check failed")
    test={tuple(meta[k]) for k,v in load_metadata()[0].items() if v=="test"}
    known=protected_hashes()
    toy=read(MAIN.parents[1]/"toybox_external/manifest.json")
    toy_crc={v[3] for v in toy["frames"].values()}
    seen=set(); byte_count=0
    for role,records in roles.items():
        require(len(records)=={"fit":24576,"monitor":4096,"reference":5000,"query":5000}[role],"Wrong role count")
        if role in {"reference","query"}:
            counts=Counter(rel.split("/")[0] for rel,_ in records)
            require(len(counts)==1000 and set(counts.values())=={5},"Incomplete semantic set")
        for rel,digest in records:
            data=(TRAIN/rel).read_bytes()
            require(hashlib.sha256(data).hexdigest()==digest and digest not in seen and digest not in known,
                    "ImageNet RGB changed or overlaps a protected image/role")
            require((len(data),hashlib.md5(data,usedforsecurity=False).hexdigest()) not in test,
                    "Selected image overlaps official ABO test metadata")
            if data.startswith(b"\x89PNG\r\n\x1a\n"):
                require(zlib.crc32(data) not in toy_crc,"Possible Toybox content match requires inspection")
            seen.add(digest);byte_count+=len(data)
    require(len(seen)==38672 and byte_count==receipts["selected_bytes"],"Active content count mismatch")
    require(sha(ROOT/"docs/records/training_images.csv.gz")==read(OUT/"abo_lock.json")["input_sha256"]["research/training_images.csv.gz"],
            "Migrated ledger changed")
    crops=read(FOLDER/"receipt.json")
    require(crops["source_sha"]==sha(MAIN/"data/manifest.json") and crops["windows_sha"]==sha(OUT/"abo_fit_windows.json") and
            crops["crop_sha"]==file_sha(FOLDER/"fit128.npy") and crops["ids_sha"]==sha(FOLDER/"ids.npy"),"Crop cache changed")
    for role in ("fit","monitor"):
        write(OUT/f"imagenet_{role}.json",[str(TRAIN/p) for p,_ in roles[role]])
    write(OUT/"imagenet_semantic.json",{k:[[str(TRAIN/p),p.split("/")[0]] for p,_ in roles[k]] for k in ("reference","query")})
    paths=["imagenet_fit.json","imagenet_monitor.json","imagenet_semantic.json","abo_fit_windows.json","schedule.npz","abo_lock.json",
           "abo_cpu_cache/receipt.json","abo_provider_check.json","abo_test_etag_semantics.json","abo_families_check.json",
           "imagenet_id_subset/receipt.json","imagenet_id_subset/roles.json","imagenet_id_subset/fit_pool_ids.json"]
    files={p:sha(OUT/p) for p in paths}
    record=dict(status="LOCKED",base_commit=old["base_commit"],spec_sha256=old["spec_sha256"],
                amendment={"authority":"user approved before performance access","id_rank_prefix":SEED,
                           "official_test":"User-approved size/ETag substitute; every case checked for MD5 semantics",
                           "official_test_direct_sha256":None},
                imagenet=receipts,files=files,active_distinct_hashes=len(seen),verified_source_bytes=byte_count,
                train_contract=dict(seed=0,arms=["C","M","S"],updates=6144,global_sources=256,
                    contrastive_views=512,negatives=510,encoder_frames=640,train_size=128,eval_size=224,
                    batch_workers_per_rank=12,amp="bf16",goal_gpu_hours=8,max_gpu_hours=12,preflight_gpu_hours=.5),
                code_sha256={p:sha(ROOT/"scripts"/p) for p in ("formation_ssl.py","formation_batches.py",
                    "formation_preflight.py","formation_progress.py","formation_tmux.sh","formation_cost.py",
                    "formation_baseline.py","formation_crop_cache.py","formation_retrieval.py","train_formation_ssl.py")},
                cross_role_duplicates=0,known_protected_sha_overlap=0,imagenet_vs_official_abo_size_md5_overlap=0,
                known_migration_sha=sha(ROOT/"docs/records/migration_manifest.tsv"),icub_digest_list_sha=sha(ICUB),
                toybox_crc_manifest_sha=sha(MAIN.parents[1]/"toybox_external/manifest.json"),
                inactive_fit_pool="metadata only; inactive contents not examined",family=family,
                source_inventory="only the approved train membership; unseen duplicates outside the acquisition scope are unknown")
    write(OUT/"data_lock.json",record)
    print("Data lock complete",len(seen),byte_count)


if __name__=="__main__":
    seal()
