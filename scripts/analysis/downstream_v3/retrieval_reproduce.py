"""Reproduction of the stored Toybox toy_map at two inference batch sizes.

The encoders run under bfloat16 autocast, so features depend slightly on batch
composition and a near-tie in a ranking can flip. This script re-encodes the
development panel with batches of 32 and of 128 (the size used for the panel features
of this study) and compares the per-object AP with the stored per-object values.
"""

from pathlib import Path

import numpy as np

from common import ARMS, OUT, TOY_DEV, encode, load_model, read, write
from extract import load_png
from retrieval_audit import STORED, V3, cohort_rows, score_protocol


def main():
    rows = read(TOY_DEV / "manifest.json")["rows"]
    names = sorted({Path(n).name for r in rows for k in ("rxplus", "ryplus", "series") for n in r.get(k, [])})
    rgb = np.stack([load_png(TOY_DEV / "png" / n) for n in names])
    index = {n: i for i, n in enumerate(names)}
    queries = [r for r in cohort_rows("toy_dev") if r["role"] == "query"]
    keys = [r["category"] + "/" + r["id"] for r in queries]
    result = dict(images=len(names), query_objects=len(keys), arms={})
    for arm in ARMS:
        model = load_model(arm)
        stored_table = read(V3 / f"{STORED[arm]}_metrics.json")["per_unit"]["toy_map"]
        stored = np.array([stored_table[k] for k in keys])
        result["arms"][arm] = dict(stored_mean=float(stored.mean()))
        for batch in (32, 128):
            pooled = np.concatenate(
                [encode(model, np.ascontiguousarray(rgb[s : s + batch]))["pooled"] for s in range(0, len(rgb), batch)])
            score = score_protocol(pooled, index, queries, queries, "category")
            mine = np.array([score[k]["map"] for k in keys])
            result["arms"][arm][f"batch_{batch}"] = dict(
                recomputed_mean=float(mine.mean()),
                max_abs_object_difference=float(np.abs(mine - stored).max()),
                objects_identical=int((mine == stored).sum()))
            print(arm, batch, result["arms"][arm][f"batch_{batch}"])
        del model
    write(OUT / "retrieval_reproduction.json", result)


if __name__ == "__main__":
    main()
