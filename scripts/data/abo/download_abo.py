"""Store the train and validation ABO JPEGs that already passed quality filtering.

Only spins in the frozen eligible manifest (train and validation buckets)
are requested. Ineligible spins and test images are not downloaded. A file
that is already a complete JPEG of the expected size is left in place.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import http.client
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlparse

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.store import (  # noqa: E402
    abo_image_path,
    dataset_config,
    dataset_root,
    jpeg_is_intact,
    load_spin_buckets,
    select_eligible_manifest,
)

_THREAD = threading.local()


def disk_bytes() -> dict:
    usage = shutil.disk_usage("/")
    return {"total": usage.total, "used": usage.used, "free": usage.free}


def view_index(spins_csv: Path, wanted: set[str]) -> dict[str, list[dict]]:
    found = {spin_id: [] for spin_id in wanted}
    with gzip.open(spins_csv, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            spin_id = row["spin_id"]
            if spin_id not in found:
                continue
            found[spin_id].append(
                {
                    "path": row["path"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "azimuth": int(row["azimuth"]),
                }
            )
    return found


def _connection(source: str) -> http.client.HTTPSConnection:
    conn = getattr(_THREAD, "conn", None)
    host = urlparse(source).netloc
    if conn is None or conn.host != host:
        if conn is not None:
            conn.close()
        conn = http.client.HTTPSConnection(host, timeout=60)
        _THREAD.conn = conn
    return conn


def _reset_connection() -> None:
    conn = getattr(_THREAD, "conn", None)
    if conn is not None:
        conn.close()
    _THREAD.conn = None


def fetch_bytes(source: str, relative: str, retries: int = 4) -> bytes:
    request_path = urlparse(source).path + quote(relative, safe="/")
    last = None
    for attempt in range(retries):
        try:
            conn = _connection(source)
            conn.request("GET", request_path)
            response = conn.getresponse()
            payload = response.read()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} for {relative}")
            return payload
        except Exception as exc:  # noqa: BLE001
            last = exc
            _reset_connection()
            time.sleep(0.3 * (attempt + 1))
    raise RuntimeError(str(last))


def store_view(view: dict, config: dict, source: str) -> dict:
    dest = abo_image_path(view["path"], config)
    record = {key: view[key] for key in ("path", "spin_id", "split", "width", "height")}
    if jpeg_is_intact(dest, view["width"], view["height"]):
        return {"status": "kept", "bytes": dest.stat().st_size, **record}
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = fetch_bytes(source, view["path"])
    partial = dest.with_name(dest.name + ".partial")
    partial.write_bytes(payload)
    if not jpeg_is_intact(partial, view["width"], view["height"]):
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded file failed integrity: {view['path']}")
    os.replace(partial, dest)
    return {"status": "saved", "bytes": len(payload), **record}


def store_spin(task: dict) -> list[dict]:
    records = []
    for view in task["views"]:
        try:
            records.append(store_view(view, task["config"], task["source"]))
        except Exception as exc:  # noqa: BLE001
            records.append(
                {
                    "status": "error",
                    "error": str(exc),
                    "path": view["path"],
                    "spin_id": view["spin_id"],
                    "split": view["split"],
                    "width": view["width"],
                    "height": view["height"],
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "datasets.yaml")
    parser.add_argument("--spins", type=Path, default=Path("/tmp/abo_meta/spins.csv.gz"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    config = dataset_config(args.config)
    root = dataset_root("abo", config)
    root.mkdir(parents=True, exist_ok=True)
    dataset_root("core50", config).mkdir(parents=True, exist_ok=True)
    dataset_root("davis2017", config).mkdir(parents=True, exist_ok=True)
    source = config["abo_spin_image_source"]
    minimum_free = int(config["min_free_bytes"])
    log = [{"stage": "start", **disk_bytes()}]
    if log[0]["free"] < minimum_free:
        raise SystemExit(f"free disk {log[0]['free']} is below {minimum_free}")

    chosen = select_eligible_manifest(load_spin_buckets(config))
    by_id = {row["spin_id"]: row for row in chosen}
    views = view_index(args.spins, set(by_id))
    tasks = []
    expected = []
    for spin_id, row in by_id.items():
        spin_views = views.get(spin_id, [])
        if len(spin_views) != 72:
            raise SystemExit(f"{spin_id} has {len(spin_views)} views in the spin table")
        tagged = []
        for view in spin_views:
            item = {**view, "spin_id": spin_id, "split": row["split"]}
            tagged.append(item)
            expected.append(item)
        tasks.append({"spin_id": spin_id, "views": tagged, "source": source, "config": config})
    print(f"spins {len(tasks)} files {len(expected)} free {log[0]['free']}", flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    manifest_path = root / "files.jsonl"
    saved = 0
    kept = 0
    failed = []
    started = time.time()
    with manifest_path.open("a") as handle:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(store_spin, task) for task in tasks]
            for finished, future in enumerate(as_completed(futures), start=1):
                try:
                    records = future.result()
                except Exception as exc:  # noqa: BLE001
                    failed.append(str(exc))
                    continue
                for record in records:
                    handle.write(json.dumps({key: record[key] for key in record if key != "error"}) + "\n")
                    if record["status"] == "saved":
                        saved += 1
                    elif record["status"] == "kept":
                        kept += 1
                    else:
                        failed.append(record["path"])
                if finished % 25 == 0 or finished == len(futures):
                    handle.flush()
                    free = disk_bytes()["free"]
                    print(
                        f"spins {finished}/{len(futures)} saved {saved} kept {kept} failed {len(failed)} free {free} elapsed {time.time()-started:.0f}s",
                        flush=True,
                    )
                    if free < minimum_free:
                        raise SystemExit(f"free disk fell to {free}")
    log.append({"stage": "download", **disk_bytes()})
    bad = []
    present = 0
    for task in expected:
        dest = abo_image_path(task["path"], config)
        if jpeg_is_intact(dest, task["width"], task["height"]):
            present += 1
        else:
            bad.append(task["path"])
    status = {
        "spins": len(by_id),
        "expected_files": len(expected),
        "present_files": present,
        "missing_or_bad": bad[:50],
        "missing_or_bad_count": len(bad),
        "download_errors": failed[:20],
        "download_error_count": len(failed),
        "test_images_requested": 0,
        "disk": log,
    }
    (root / "store_status.json").write_text(json.dumps(status, indent=2) + "\n")
    report_dir = ROOT / "outputs" / "abo_prep"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "image_store.json").write_text(json.dumps({**status, "abo_root": str(root)}, indent=2) + "\n")
    print(json.dumps({"present": present, "expected": len(expected), "bad": len(bad), "errors": len(failed)}, indent=2), flush=True)
    if bad or failed:
        raise SystemExit("some ABO files are missing or failed the JPEG check")


if __name__ == "__main__":
    main()
