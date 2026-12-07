"""Extract, cache, then run stage 0 and the stage-1 pilot as subjects become ready."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from smoothie.crossview_change.data.build_manifest import build_manifest, role_of
from smoothie.crossview_change.data.extract_archives import NAMES
from smoothie.crossview_change.io_utils import read_json, sha256_json, write_json
from smoothie.crossview_change.paths import DATA, DEX_ROOT, DECISION_DIR, FEATURE_DIR, MANIFEST, ROOT
from smoothie.crossview_change.spec import SUBJECTS


def _cache_running() -> bool:
    result = subprocess.run(["ps", "-eo", "cmd"], capture_output=True, text=True, check=False)
    return "crossview_change.features.cache_frozen" in result.stdout


def _complete_subjects() -> list[str]:
    return [subject for subject in NAMES if (DEX_ROOT / subject / ".extract_complete").is_file()]


def _write_manifest() -> tuple[int, list[str]]:
    payload = build_manifest()
    complete = set(_complete_subjects())
    payload["sequences"] = [item for item in payload["sequences"] if item["subject"] in complete]
    stage = [subject for index, subject in enumerate(SUBJECTS) if role_of(index) in {"fit", "calibration", "val"}]
    payload["missing_subjects"] = [subject for subject in stage if subject not in complete]
    payload["excluded_sequences"] = sum(1 for item in payload["sequences"] if item["excluded"])
    payload["duplicate_sequences"] = sum(1 for item in payload["sequences"] if item.get("duplicate_slots", 0) > 0)
    payload.pop("hash", None)
    payload["hash"] = sha256_json({key: value for key, value in payload.items() if key != "hash"})
    write_json(MANIFEST, payload)
    return len(payload["sequences"]), payload["missing_subjects"]


def _cached_count() -> int:
    return len(list(FEATURE_DIR.glob("*.npz"))) if FEATURE_DIR.is_dir() else 0


def _child_env() -> dict:
    env = os.environ.copy()
    src = str(ROOT / "src")
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src if not previous else src + os.pathsep + previous
    return env


def _run_cache() -> None:
    first = subprocess.Popen(
        [sys.executable, "-m", "smoothie.crossview_change.features.cache_frozen", "--gpu", "0", "--shard", "0", "--shards", "2", "--batch-images", "24"],
        cwd=ROOT,
        env=_child_env(),
    )
    second = subprocess.Popen(
        [sys.executable, "-m", "smoothie.crossview_change.features.cache_frozen", "--gpu", "1", "--shard", "1", "--shards", "2", "--batch-images", "24"],
        cwd=ROOT,
        env=_child_env(),
    )
    first.wait()
    second.wait()
    if first.returncode or second.returncode:
        raise SystemExit(f"cache failed {first.returncode} {second.returncode}")


def _free_archives() -> None:
    for subject in _complete_subjects():
        metas = list((DEX_ROOT / subject).glob("*/meta.yml"))
        archive = DATA / "raw" / "dexycb" / "archives" / f"{subject}.tar.gz"
        if len(metas) == 100 and archive.is_file():
            archive.unlink()
            print(f"removed verified archive {archive.name}", flush=True)
    rgb_only = DATA / "raw" / "dexycb" / "dexycb_20200709-subject-01.tar"
    if rgb_only.is_file() and "20200709-subject-01" in _complete_subjects():
        rgb_only.unlink()
        print("removed rgb-only subject-01 tar", flush=True)


def main() -> None:
    while True:
        if _cache_running():
            time.sleep(20)
            continue
        count, missing = _write_manifest()
        cached = _cached_count()
        print(f"subjects_ready={8 - len(missing)} sequences={count} cached={cached} missing={missing}", flush=True)
        _free_archives()
        if cached < count:
            _run_cache()
            continue
        if missing:
            time.sleep(30)
            continue
        break
    subprocess.run([sys.executable, "scripts/experiments/crossview_change/run_crossview_change.py", "--stage", "signal"], cwd=ROOT, check=True)
    decision = read_json(DECISION_DIR / "signal.json")
    print(decision, flush=True)
    if decision["status"] != "signal_pass":
        raise SystemExit(decision["status"])
    subprocess.run([sys.executable, "scripts/experiments/crossview_change/run_crossview_change.py", "--stage", "pilot"], cwd=ROOT, check=True)
    free = shutil.disk_usage(ROOT).free
    write_json(DECISION_DIR / "disk_after_pilot.json", {"free_bytes": free})
    print("pilot training finished", flush=True)


if __name__ == "__main__":
    main()
