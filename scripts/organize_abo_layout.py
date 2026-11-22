"""Move stored ABO spins into eligible/train, eligible/val, and ineligible.

JPEG files are renamed into place. Nothing is copied or downloaded.
The bucket of each spin comes from the existing pair and triplet results.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.store import (  # noqa: E402
    abo_dirs,
    dataset_config,
    jpeg_is_intact,
    load_json,
    load_pair_eligibility,
    select_spins_to_store,
)

EXPECTED = {"train": 1972, "val": 418, "ineligible": 2608}


def assign_buckets(prep: Path) -> dict[str, str]:
    quality = load_pair_eligibility(prep / "spin_records.jsonl", prep / "train_tertiles.json")
    chosen = select_spins_to_store(
        load_json(prep / "spin_measurements.json"),
        load_json(prep / "split.json"),
        load_json(prep / "excluded_spins.json"),
        quality,
    )
    buckets = {row["spin_id"]: row["split"] for row in chosen}
    for spin_id, stats in quality.items():
        if spin_id in buckets or stats.get("split") not in ("train", "val"):
            continue
        buckets[spin_id] = "ineligible"
    counts = {name: sum(value == name for value in buckets.values()) for name in EXPECTED}
    if counts != EXPECTED:
        raise SystemExit(f"bucket counts {counts} do not match the saved quality result {EXPECTED}")
    return buckets


def manifest_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def csv_path_of(row: dict) -> str:
    return row.get("csv_path") or row["path"]


def check_rows(rows: list[dict], locate) -> tuple[int, int, list[str]]:
    bad = []

    def _one(row):
        path = locate(row)
        if jpeg_is_intact(path, row["width"], row["height"]) and path.stat().st_size == row["bytes"]:
            return None
        return row["path"]

    with ThreadPoolExecutor(max_workers=32) as pool:
        for index, failure in enumerate(pool.map(_one, rows), start=1):
            if failure:
                bad.append(failure)
            if index % 50000 == 0:
                print(f"checked {index}/{len(rows)} bad {len(bad)}", flush=True)
    total_bytes = 0
    for row in rows:
        path = locate(row)
        if path.is_file():
            total_bytes += path.stat().st_size
    return len(rows) - len(bad), total_bytes, bad


def main() -> None:
    config = dataset_config()
    root = Path(config["abo"])
    dirs = abo_dirs(config)
    prep = ROOT / "outputs" / "abo_prep"
    buckets = assign_buckets(prep)
    rows = manifest_rows(root / "files.jsonl")
    spins = {}
    for row in rows:
        relative = csv_path_of(row)
        parts = Path(relative).parts
        spin_id = parts[-2]
        spins.setdefault(spin_id, parts[0])
        if spin_id not in buckets:
            raise SystemExit(f"manifest spin {spin_id} has no quality bucket")
    if set(spins) != set(buckets):
        raise SystemExit(f"manifest spins {len(spins)} and quality spins {len(buckets)} differ")
    print(f"assigned { {name: sum(v == name for v in buckets.values()) for name in EXPECTED} }", flush=True)

    def before(row):
        return root / "spins" / "original" / csv_path_of(row)

    def after(row):
        return root / dirs[buckets[Path(csv_path_of(row)).parts[-2]]] / csv_path_of(row)

    already = sum(1 for spin_id, prefix in spins.items() if (root / dirs[buckets[spin_id]] / prefix / spin_id).is_dir())
    pending = len(spins) - already
    print(f"spin folders already moved {already} pending {pending}", flush=True)
    if pending:
        print("integrity before move", flush=True)
        pending_rows = [row for row in rows if not after(row).is_file()]
        ok, total_bytes, bad = check_rows(pending_rows, before)
        print(f"before ok {ok} bytes {total_bytes} bad {len(bad)}", flush=True)
        if bad:
            raise SystemExit("integrity failed before the move")
        for spin_id, prefix in spins.items():
            src = root / "spins" / "original" / prefix / spin_id
            dest = root / dirs[buckets[spin_id]] / prefix / spin_id
            if dest.is_dir() and not src.exists():
                continue
            if not src.is_dir() or dest.exists():
                raise SystemExit(f"cannot move {src} -> {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.rename(src, dest)
        original = root / "spins" / "original"
        leftover = [path for path in original.rglob("*") if path.is_file()] if original.exists() else []
        if leftover:
            raise SystemExit(f"{len(leftover)} files were left in spins/original")
        if original.exists():
            for directory in sorted((path for path in original.rglob("*") if path.is_dir()), key=lambda item: len(item.parts), reverse=True):
                directory.rmdir()
            original.rmdir()
            parent = root / "spins"
            if parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()

    print("integrity after move", flush=True)
    ok, total_bytes, bad = check_rows(rows, after)
    print(f"after ok {ok} bytes {total_bytes} bad {len(bad)}", flush=True)
    if bad or ok != len(rows):
        raise SystemExit("integrity failed after the move")

    updated = []
    folder_bytes = {name: 0 for name in EXPECTED}
    folder_files = {name: 0 for name in EXPECTED}
    for row in rows:
        relative = csv_path_of(row)
        spin_id = Path(relative).parts[-2]
        kind = buckets[spin_id]
        row["csv_path"] = relative
        row["bucket"] = kind
        row["path"] = f"{dirs[kind]}/{relative}"
        row["bytes"] = (root / row["path"]).stat().st_size
        folder_bytes[kind] += row["bytes"]
        folder_files[kind] += 1
        updated.append(row)
    manifest = root / "files.jsonl"
    temporary = root / "files.jsonl.tmp"
    with temporary.open("w") as handle:
        for row in updated:
            handle.write(json.dumps(row) + "\n")
    os.replace(temporary, manifest)
    summary = {
        "spins": {name: sum(value == name for value in buckets.values()) for name in EXPECTED},
        "files": folder_files,
        "bytes": folder_bytes,
        "spin_map": buckets,
    }
    (root / "spin_buckets.json").write_text(json.dumps({"counts": summary["spins"], "spins": buckets}, indent=2) + "\n")
    (root / "layout_status.json").write_text(json.dumps({key: summary[key] for key in ("spins", "files", "bytes")}, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ("spins", "files", "bytes")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
