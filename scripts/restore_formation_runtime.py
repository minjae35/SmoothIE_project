"""Restore source code for a historical Formation run without reading images or running it.

Run with a revision name and --check to verify the implementation against the
local run's data_lock.json. Without --check, install into a new implementation
directory under that run. Existing implementations are only verified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

SCRIPTS = Path(__file__).resolve().parent
RUNS = SCRIPTS.parent / "outputs/smoothie_analysis"
REVISIONS = ("formation_ssl_15360", "formation_ssl_task_gate", "formation_ssl_ms_exploratory")
MODULES = ("formation_abo_lock", "formation_baseline", "formation_batches", "formation_cost",
           "formation_crop_cache", "formation_preflight", "formation_progress", "formation_retrieval",
           "formation_ssl", "train_formation_ssl", "eval_formation_ssl")


def build(revision, destination):
    """Build standalone, byte-reproducible sources from v3 plus cumulative revisions."""
    end = REVISIONS.index(revision)
    imports = re.compile(r"^(\s*from )(" + "|".join(MODULES) + r")( import )", re.MULTILINE)
    sources = {f"expanded_{name}.py": SCRIPTS / f"{name}.py" for name in MODULES}
    sources["expanded_summarize.py"] = SCRIPTS / "analysis/summarize_formation.py"
    for name, source in sources.items():
        (destination / name).write_text(imports.sub(r"\1expanded_\2\3", source.read_text()))
    shutil.copyfile(SCRIPTS / "formation_tmux.sh", destination / "formation_tmux.sh")
    for name in REVISIONS[:end+1]:
        if name == "formation_ssl_task_gate":
            shutil.copyfile(SCRIPTS / "analysis/formation_statistics.py", destination / "task_statistics.py")
        patch = SCRIPTS / "formation_revisions" / f"{name}.patch"
        subprocess.run(["patch", "--silent", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)],
                       cwd=destination, check=True)
    for path in destination.glob("*.sh"):
        path.chmod(0o755)


def code_hashes(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.iterdir() if p.suffix in {".py", ".sh"}}


def restore(run, check):
    destination = run / "implementation"
    lock = run / "data_lock.json"
    if check and not lock.is_file():
        raise FileNotFoundError(lock)
    if not check:
        run.mkdir(parents=True, exist_ok=True)
    # Stage on the same filesystem for atomic installation of a new runtime.
    with tempfile.TemporaryDirectory(dir=None if check else run) as tmp:
        staged = Path(tmp) / "implementation"
        staged.mkdir()
        build(run.name, staged)
        expected = code_hashes(staged)
        if lock.exists() and expected != json.loads(lock.read_text())["code_sha256"]:
            raise ValueError("Restored sources do not match the recorded code hashes")
        if destination.exists():
            if expected != code_hashes(destination):
                raise ValueError(f"Existing implementation differs: {destination}")
        elif not check:
            staged.rename(destination)
    print(f"{run.name}: {len(expected)} source files verified" if lock.exists()
          else f"{run.name}: source restored without a local receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", choices=REVISIONS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    restore(RUNS / args.revision, args.check)
