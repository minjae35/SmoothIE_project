"""Extract RGB, labels, and metadata. Depth frames are not part of this design."""

from __future__ import annotations

import tarfile
from pathlib import Path

from smoothie.crossview_change.paths import DEX_ARCHIVES, DEX_ROOT

NAMES = (
    "20200709-subject-01",
    "20200813-subject-02",
    "20200820-subject-03",
    "20200903-subject-04",
    "20200908-subject-05",
    "20200918-subject-06",
    "20200928-subject-07",
    "20201022-subject-10",
)


def _keep(name: str) -> bool:
    return (
        name.endswith("/meta.yml")
        or name.endswith("/pose.npz")
        or "/color_" in name
        or "/labels_" in name
    )


def extract_one(archive: Path) -> None:
    """Stream the archive once. gzip checks its CRC when the stream ends."""
    subject = archive.name.replace(".tar.gz", "")
    marker = DEX_ROOT / subject / ".extract_complete"
    if marker.is_file():
        print(f"skip {archive.name}", flush=True)
        return
    DEX_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"extract {archive.name}", flush=True)
    count = 0
    with tarfile.open(archive, "r|gz") as handle:
        for item in handle:
            if not item.isfile() or not _keep(item.name):
                continue
            handle.extract(item, DEX_ROOT, filter="data")
            count += 1
            if count % 20000 == 0:
                print(f"{subject} files={count}", flush=True)
    marker.write_text(f"{archive.stat().st_size}\n")
    print(f"done {archive.name} files={count}", flush=True)


def main() -> None:
    pending = [DEX_ARCHIVES / f"{name}.tar.gz" for name in NAMES]
    missing = [path.name for path in pending if not path.is_file()]
    if missing:
        raise SystemExit(f"archives not ready: {missing}")
    for archive in pending:
        extract_one(archive)


if __name__ == "__main__":
    main()
