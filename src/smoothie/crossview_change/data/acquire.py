"""Keep the stage-1 DexYCB archives moving without opening extra Drive streams."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from smoothie.crossview_change.data.extract_archives import NAMES, extract_one
from smoothie.crossview_change.paths import DEX_ARCHIVES, DEX_ROOT

DRIVE = {
    "20200709-subject-01": "1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk",
    "20200813-subject-02": "1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62",
    "20200820-subject-03": "1FkUxas8sv8UcVGgAzmSZlJw1eI5W5CXq",
    "20200903-subject-04": "14up6qsTpvgEyqOQ5hir-QbjMB_dHfdpA",
    "20200908-subject-05": "1NBA_FPyGWOQF5-X9ueAat5g8lDMz-EmS",
    "20200918-subject-06": "1UWIN2-wOBZX2T0dkAi4ctAAW8KffkXMQ",
}


def _complete(name: str) -> bool:
    return (DEX_ARCHIVES / f"{name}.tar.gz").is_file()


def _partial(name: str) -> bool:
    return any(DEX_ARCHIVES.glob(f"{name}.tar.gz*"))


def _extracted(name: str) -> bool:
    return (DEX_ROOT / name / ".extract_complete").is_file()


def _gdown_count() -> int:
    result = subprocess.run(["ps", "-eo", "cmd"], capture_output=True, text=True, check=False)
    return sum(1 for line in result.stdout.splitlines() if "gdown" in line and "drive.google.com" in line)


def _start(name: str) -> None:
    destination = DEX_ARCHIVES / f"{name}.tar.gz"
    log = DEX_ARCHIVES / f"{name}.log"
    with log.open("ab") as handle:
        subprocess.Popen(
            [
                "/venv/smoothie/bin/gdown",
                "--continue",
                f"https://drive.google.com/uc?id={DRIVE[name]}",
                "-O",
                str(destination),
            ],
            cwd=DEX_ARCHIVES,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    print(f"start {name}", flush=True)


def main() -> None:
    DEX_ARCHIVES.mkdir(parents=True, exist_ok=True)
    while True:
        if _gdown_count() < 2:
            for name in NAMES:
                if name not in DRIVE or _extracted(name) or _complete(name) or _partial(name):
                    continue
                _start(name)
                break
        for name in NAMES:
            archive = DEX_ARCHIVES / f"{name}.tar.gz"
            if _complete(name) and not _extracted(name):
                extract_one(archive)
                break
        if all(_extracted(name) for name in NAMES):
            print("all stage-1 subjects extracted", flush=True)
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
