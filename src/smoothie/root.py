"""Repository root.

Raw datasets stay outside this tree. Checkpoints, feature caches, and logs
live under outputs/.
"""

from pathlib import Path


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "configs" / "datasets.yaml").is_file():
            return parent
    raise FileNotFoundError("repository root")
