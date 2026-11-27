"""Reproduce the v3 ABO pool from reviewed metadata, without scoring protected RGB."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smoothie.data.abo import ROI_AZIMUTHS
from smoothie.data.store import dataset_root

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/smoothie_analysis/formation_ssl_v3"
MAIN = ROOT / "outputs/smoothie_analysis/smooth_representation_v1/main_seed0"
EXPECTED = "13603cc256794ae9e0537106700dc4b30ac7da31b21b7bd7d61bf2cf5d7b188e"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    cohort = MAIN / "training_cohort.json"
    source = MAIN / "data/manifest.json"
    ledger = ROOT / "docs/records/training_images.csv.gz"
    catalog = ROOT / "outputs/smoothie_train/pair_catalog.json"
    prep = ROOT / "outputs/abo_prep"
    require(sha(source) == EXPECTED == read(cohort)["manifest"], "Reviewed manifest mismatch")
    m = read(source)
    rows = m["rows"]
    groups = read(prep / "split.json")["groups"]
    banned = {s for g in groups if g["split"] != "train" or g["quarantine"] for s in g["spin_ids"]}
    banned.update(s for g in read(prep/"excluded_spins.json")["groups"] for s in g["spin_ids"])
    banned.update(read(prep/"quarantine.json")["incomplete_spin_ids"])
    catalog_rows = {r["spin_id"]: r for r in read(catalog)["spins"]}
    edges = {s: set(map(tuple, r["near"])) for s, r in catalog_rows.items()}
    with gzip.open(ledger, "rt") as stream:
        published = list(csv.DictReader(stream))
    require(len(rows) == len(published), "Ledger length changed")
    data_root = dataset_root("formation_data")
    spin = []
    for i, (r, pub) in enumerate(zip(rows, published)):
        if r["source"] != "spin":
            continue
        path = data_root / pub["path"]
        require(int(pub["row"]) == i and path == Path(r["path"]) and
                all(str(r[k]) == pub[k] for k in ("role","source","group","family","category","spin","az","sha")),
                "CSV does not match pinned manifest")
        require(r["spin"] not in banned and r["az"] in catalog_rows[r["spin"]]["passed"] and
                r["square"] == catalog_rows[r["spin"]]["square"], "Spin, view or crop no longer eligible")
        spin.append(r)
    with ThreadPoolExecutor(8) as pool:
        for r, digest in zip(spin, pool.map(lambda r: sha(r["path"]), spin)):
            require(r["sha"] == digest, "Raw ABO content changed")
    fit = [r for r in spin if r["role"] == "fit"]
    monitor = [r for r in spin if r["role"] == "monitor"]
    intersections = {k:len({r[k] for r in fit} & {r[k] for r in monitor})
                     for k in ("sha","spin","family","group")}
    intersections["excluded_hash"] = len({r["sha"] for r in fit} & {e[2] for e in m["excluded"]})
    intersections["dev64_family"] = len({r["family"] for r in fit} & set(read(MAIN/"dev_readout_lock.json")["families"]))
    secondary = read(MAIN/"abo_secondary_dev_reserve.json")["units"]
    intersections["reserved_development_component"] = len({r["group"] for r in fit} & {s["component"] for s in secondary})
    prior = ROOT/"outputs/smoothie_analysis"
    spatial = read(prior/"spatial_readout/split_manifest.json")
    protected_families = set(read(prior/"masked_center/manifest.json")["holdout_families"])
    protected_families.update(r["family"] for r in spatial["hold_rows"])
    intersections["historical_holdout_family"] = len({r["family"] for r in fit} & protected_families)
    intersections["historical_holdout_spin"] = len({r["spin"] for r in fit} & set(spatial["hold_spins"]))
    intersections["all_reviewed_monitor_sha"] = len({r["sha"] for r in fit} &
                                                     {r["sha"] for r in rows if r["role"]=="monitor"})
    require(not any(intersections.values()), f"Split overlap: {intersections}")
    windows = []
    for w in m["windows"]:
        obs = [rows[i] for i in w["slots"]]
        center = obs[2]
        if center["role"] != "fit":
            continue
        az = [r["az"] for r in obs]
        require(all(r["role"] == "fit" and r["source"] == "spin" and r["spin"] == center["spin"]
                    for r in obs), "Mixed window")
        require(len(az) == 5 and all((b-a)%72 == 1 and (a,b) in edges[center["spin"]]
                                    for a,b in zip(az,az[1:])), "Invalid motion correspondence")
        if ROI_AZIMUTHS.isdisjoint(az):
            windows.append(dict(id=w["id"],slots=w["slots"],family=center["family"],group=center["group"]))
    counts = Counter(w["family"] for w in windows)
    for w in windows:
        w["weight"] = 1/counts[w["family"]]
    OUT.mkdir(parents=True, exist_ok=True)
    bank = OUT/"abo_fit_windows.json"
    bank.write_text(json.dumps(windows,separators=(",",":"))+"\n")
    counts_by_role = {}
    for role, rr in (("fit",fit),("monitor",monitor)):
        counts_by_role[role] = dict(rows=len(rr),**{k:len({r[k] for r in rr}) for k in ("spin","family","group","category")})
    # The signed-off receipt uses the original ledger label. Open the file at
    # its current location while preserving that label and the receipt digest.
    ledger_label = "research/training_images.csv.gz"
    return dict(input_sha256={ledger_label if p == ledger else str(p.relative_to(ROOT)):sha(p) for p in (
        source,cohort,ledger,catalog,prep/"split.json",prep/"roi_mask_rule.json",prep/"excluded_spins.json",
        prep/"quarantine.json",prior/"masked_center/manifest.json",prior/"spatial_readout/split_manifest.json",MAIN/"dev_readout_lock.json",MAIN/"abo_secondary_dev_reserve.json")},
        raw_hashes_checked=len(spin),spin_only=counts_by_role,documented_groups_including_other_sources=m["summary"]["groups"],
        verified_overlaps=intersections,protected_scope="reviewed exclusion hash and identity ledgers; no protected RGB opened",
        original_fit_windows=m["summary"]["windows"]["fit"],eligible_fit_windows=len(windows),
        eligible_families=len(counts),eligible_components=len({w["group"] for w in windows}),
        window_sha256=sha(bank),gallery_reviewed_excluded=read(MAIN/"gallery_independence.json")["graphs"]["reviewed"]["reference_count"],
        gallery_sensitivity_sha256=sha(MAIN/"gallery_sensitivity.json"))


if __name__ == "__main__":
    result = audit()
    (OUT/"abo_lock.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
