"""Build the reviewed v3 role lists from an approved ILSVRC2012 train tree.

The optional existing role CSV uses path,sha256,role (fit/monitor/reference/query).
It takes precedence over reconstruction. The protected digest input is a newline
list from the data custodian covering sealed material; only digests are inspected.
The caller supplies the train tree, never a parent also containing val/test.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from formation_abo_lock import MAIN, OUT, ROOT, read, require, sha


def indexed_rows(path, root, canonical):
    """Validate identities and digests without opening unselected images."""
    seen = set()
    with path.open() as handle:
        for r in csv.DictReader(handle):
            rel = r["path"]
            if rel not in canonical or not re.fullmatch("[0-9a-f]{64}",r["sha256"]) or rel in seen:
                raise ValueError(f"Invalid or repeated train index row: {rel}")
            seen.add(rel)
            yield r,root/rel


def make(root, deny_path, existing, content_index=None, fetch=False):
    from formation_imagenet_ranges import catalog, members, materialize
    require(not (OUT/"data_lock.json").exists() or read(OUT/"data_lock.json")["status"]!="LOCKED",
            "Preserve existing locked run")
    require(not (existing and content_index),"Select either an existing cohort or a full content index")
    canonical = None
    folders = []
    if existing or content_index:
        canonical = members(catalog(root.parent/"ILSVRC2012_metadata"))
    else:
        require(not fetch, "Subset fetch needs an existing cohort or a complete content index")
        folders = sorted(p for p in root.iterdir() if p.is_dir())
        require(len(folders)==1000 and all(re.fullmatch(r"n[0-9]{8}",p.name) for p in folders),
                "Expected the approved 1000-class ILSVRC2012 train tree")
    protected = {line.strip().lower() for line in deny_path.read_text().splitlines() if line.strip()}
    require(protected and all(re.fullmatch("[0-9a-f]{64}",v) for v in protected),"Invalid protected digest list")
    m = read(MAIN/"data/manifest.json")
    abo_fit = {r["sha"] for r in m["rows"] if r["role"]=="fit" and r["source"]=="spin"}
    require(not abo_fit & protected,"Protected content overlaps ABO fit")
    banned = protected | {r["sha"] for r in m["rows"]} | {r[2] for r in m["excluded"]}
    photos = {}
    roles = defaultdict(list)
    if existing is not None:
        for r,p in indexed_rows(existing,root,canonical):
            key = r["sha256"]
            require(key not in banned and key not in photos,"Invalid existing membership")
            photos[key] = p
            roles[r["role"]].append(key)
    else:
        conflict = set()
        def add(key,p):
            if key not in banned:
                if key in photos and photos[key].parent != p.parent:
                    conflict.add(key)
                else:
                    photos.setdefault(key,p)
        if content_index:
            n = 0
            for r,p in indexed_rows(content_index,root,canonical):
                add(r["sha256"],p)
                n += 1
            require(n==len(canonical),"Content index does not cover all canonical train members")
        else:
            for folder in folders:
                files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg",".jpeg"))
                with ThreadPoolExecutor(8) as pool:
                    for p,key in zip(files,pool.map(sha,files)):
                        add(key,p)
        for key in conflict:
            photos.pop(key)
        by_class = defaultdict(list)
        for key in sorted(photos):
            by_class[photos[key].parent.name].append(key)
        require(len(by_class)==1000 and all(len(keys)>=10 for keys in by_class.values()),"Missing semantic coverage")
        for keys in by_class.values():
            roles["reference"].extend(keys[:5])
            roles["query"].extend(keys[5:10])
        remainder = sorted(photos.keys()-set(roles["reference"])-set(roles["query"]))
        roles["fit"],roles["monitor"] = remainder[:65536], remainder[65536:69632]
    require({k:len(v) for k,v in roles.items()}==dict(fit=65536,monitor=4096,reference=5000,query=5000),
            "Incomplete original role assignment")
    for role in ("reference","query"):
        counts = Counter(photos[k].parent.name for k in roles[role])
        require(len(counts)==1000 and set(counts.values())=={5},"Incorrect semantic panel")
    chosen = sorted(roles["fit"])[:24576]
    active = chosen + roles["monitor"] + roles["reference"] + roles["query"]
    if fetch:
        materialize(((str(photos[k].relative_to(root)),k) for k in active),root,canonical)
    if existing or content_index:
        with ThreadPoolExecutor(8) as pool:
            for path,key,actual in zip((photos[k] for k in active),active,pool.map(sha,(photos[k] for k in active))):
                require(actual==key,f"Selected RGB content changed: {path}")
    outputs = dict(imagenet_fit=[str(photos[k]) for k in chosen],imagenet_monitor=[str(photos[k]) for k in roles["monitor"]],
                   imagenet_semantic={role:[[str(photos[k]),photos[k].parent.name] for k in roles[role]]
                                     for role in ("reference","query")},
                   imagenet_membership={k:sorted(v) for k,v in roles.items()})
    files = {}
    for name,d in outputs.items():
        p = OUT/(name+".json")
        p.write_text(json.dumps(d)+"\n")
        files[p.name]=sha(p)
    for name in ("abo_lock.json","abo_fit_windows.json","schedule.npz"):
        files[name]=sha(OUT/name)
    require(files["abo_fit_windows.json"]==read(OUT/"abo_lock.json")["window_sha256"],"ABO pool changed")
    record = dict(status="LOCKED",files=files,source_train=str(root),source_roles=str(existing) if existing else None,
                  source_roles_sha256=sha(existing) if existing else None,
                  content_index_sha256=sha(content_index) if content_index else None,
                  verified_active_rgb=len(active),protected_digest_count=len(protected),
                  protected_digest_sha256=sha(deny_path),approved_root_and_denylist_supplied_by_operator=True,
                  spec_sha256=sha(ROOT/"docs/SmoothIE_Formation_SSL_Codex_KO.md"),
                  role_counts={k:len(v) for k,v in roles.items()},active_fit=len(chosen),
                  choice="reserve per-class semantic panel first; SHA order fit pool then monitor on reconstruction")
    p = OUT/"data_lock.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n")
    tmp.replace(p)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train",type=Path)
    parser.add_argument("protected_sha256",type=Path)
    parser.add_argument("--existing-roles",type=Path)
    parser.add_argument("--content-index",type=Path,help="Complete approved path,sha256 CSV for train")
    parser.add_argument("--fetch-selected",action="store_true",help="Fetch only selected train members using TAR byte ranges")
    args=parser.parse_args()
    make(args.train.resolve(),args.protected_sha256,args.existing_roles,args.content_index,args.fetch_selected)
