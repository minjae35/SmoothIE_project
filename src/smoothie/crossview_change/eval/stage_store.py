"""Disk checkpoints for pilot evaluation stages.

A completed stage is a JSON file with ``complete: true``. Large vectors sit
beside it in an npz. A crash while writing leaves the previous complete file
in place, so a later run continues from the last finished stage.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from smoothie.crossview_change.io_utils import jsonable, read_json
from smoothie.crossview_change.paths import EVAL_DIR


def _base(name: str, root: Path | None) -> Path:
    return (root or EVAL_DIR) / "stages" / name


def write_stage(name: str, payload: dict, arrays: dict | None = None, root: Path | None = None) -> None:
    base = _base(name, root)
    base.parent.mkdir(parents=True, exist_ok=True)
    if arrays:
        destination = Path(str(base) + ".npz")
        temporary = Path(str(destination) + ".partial")
        with temporary.open("wb") as handle:
            np.savez(handle, **{key: np.asarray(value) for key, value in arrays.items()})
        temporary.replace(destination)
    body = jsonable(payload)
    body["complete"] = True
    destination = Path(str(base) + ".json")
    temporary = Path(str(destination) + ".partial")
    temporary.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)


def read_stage(name: str, root: Path | None = None) -> dict | None:
    path = Path(str(_base(name, root)) + ".json")
    if not path.is_file():
        return None
    payload = read_json(path)
    if payload.get("complete") is not True:
        return None
    array_path = path.with_suffix(".npz")
    if array_path.is_file():
        with np.load(array_path) as stored:
            payload["_arrays"] = {key: stored[key].copy() for key in stored.files}
    return payload
