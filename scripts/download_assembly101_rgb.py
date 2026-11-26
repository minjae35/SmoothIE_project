"""Download the locked Assembly101 RGB subset onto the external drive.

Only the manifest's 633 train videos are requested. Validation, test, other
cameras, poses, features, and the rest of the dataset are never requested.
Finished files go to the dataset directory. Incomplete files and the Hub
cache stay under the external cache directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REVISION = "bfc15ea5e3f0bc8f8c232af6c1b45aa137a9d967"
CAMERAS = {"C10095_rgb.mp4", "C10119_rgb.mp4", "C10395_rgb.mp4"}
EXPECTED_FILES = 633
EXPECTED_RECORDINGS = 211
EXPECTED_BYTES = 655_945_763_007
DEFAULT_DEST = Path("/Volumes/MyPassport_WD_4TB/Datasets/Assembly101")
DEFAULT_CACHE = Path("/Volumes/MyPassport_WD_4TB/.hf_cache")
VOLUME = "/Volumes/MyPassport_WD_4TB/"


def require_external(path: Path) -> Path:
    text = str(path.expanduser())
    if not text.startswith(VOLUME):
        raise SystemExit(f"경로는 외장하드 안이어야 합니다: {text}")
    return Path(text)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text())
    files = payload["files"]
    recordings = {row["recording"] for row in files}
    if payload["dataset"] != "cvml-nus/assembly101" or payload["revision"] != REVISION:
        raise SystemExit("manifest dataset or revision does not match the pinned lock")
    if len(REVISION) != 40:
        raise SystemExit("pinned revision is not a full commit hash")
    if len(files) != EXPECTED_FILES or len(recordings) != EXPECTED_RECORDINGS:
        raise SystemExit("manifest is not the locked 211 recordings / 633 videos")
    if sum(row["bytes"] for row in files) != EXPECTED_BYTES:
        raise SystemExit("manifest total size does not match the locked subset")
    roles = {row["role"] for row in files}
    if roles != {"fit", "diagnostic"}:
        raise SystemExit("manifest does not keep the fit and diagnostic split")
    seen = set()
    for row in files:
        name = Path(row["path"]).name
        if name not in CAMERAS or not row["path"].startswith("recordings/"):
            raise SystemExit(f"refusing a path outside the locked cameras: {row['path']}")
        if row["path"] in seen or len(row["sha256"]) != 64:
            raise SystemExit(f"refusing an unexpected manifest row: {row['path']}")
        seen.add(row["path"])
    return payload


def verified(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256_file(path) == digest


def pin_cache(cache: Path) -> None:
    hub = cache / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    (cache / "partial").mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(hub)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub)
    os.environ["HF_XET_CACHE"] = str(cache / "xet")


def keep_awake() -> subprocess.Popen | None:
    if sys.platform != "darwin":
        return None
    return subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])


def download_one(row: dict, dest: Path, cache: Path) -> str:
    from huggingface_hub import hf_hub_url
    from huggingface_hub.file_download import http_get
    from huggingface_hub.utils import build_hf_headers, get_token

    final = dest / row["path"]
    if verified(final, row["bytes"], row["sha256"]):
        return "skip"
    if final.exists():
        final.unlink()
    partial = cache / "partial" / (row["path"] + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    if partial.exists() and partial.stat().st_size > row["bytes"]:
        partial.unlink()
    url = hf_hub_url(
        "cvml-nus/assembly101",
        row["path"],
        repo_type="dataset",
        revision=REVISION,
    )
    with partial.open("ab") as handle:
        http_get(
            url,
            handle,
            resume_size=handle.tell(),
            headers=build_hf_headers(token=get_token()),
            expected_size=row["bytes"],
            displayed_filename=row["path"],
        )
        handle.flush()
    if not verified(partial, row["bytes"], row["sha256"]):
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"size or sha256 mismatch: {row['path']}")
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(partial, final)
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the locked Assembly101 RGB subset.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("assembly101_rgb_manifest.json"))
    args = parser.parse_args()
    dest = require_external(args.dest)
    cache = require_external(args.cache)
    manifest = load_manifest(args.manifest)
    dest.mkdir(parents=True, exist_ok=True)
    pin_cache(cache)
    from huggingface_hub.utils import get_token

    if not get_token():
        raise SystemExit("Hugging Face 토큰이 없습니다. 먼저 `hf auth login`을 실행하세요.")
    awake = keep_awake()
    done = 0
    skipped = 0
    try:
        for index, row in enumerate(manifest["files"], start=1):
            status = download_one(row, dest, cache)
            if status == "skip":
                skipped += 1
            else:
                done += 1
            print(f"[{index}/{EXPECTED_FILES}] {status} {row['role']} {row['path']}", flush=True)
    except KeyboardInterrupt:
        print("중단되었습니다. 같은 명령으로 다시 실행하면 검증된 파일은 건너뛰고 이어서 받습니다.", file=sys.stderr)
        raise SystemExit(130)
    finally:
        if awake is not None:
            awake.wait(timeout=5)
    print(f"완료: 새로 받음 {done}, 검증 후 건너뜀 {skipped}, 합계 {EXPECTED_BYTES} bytes")


if __name__ == "__main__":
    main()
