"""Paired 10,000-family bootstrap of the pooled ABO feature covariance spectrum."""

import os

# One BLAS thread per worker avoids oversubscription.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/vsr_budget_v2"
AN = ROOT / "outputs/smoothie_analysis"


def block(pair):
    start, stop = pair
    result = []
    for i in range(start, stop, 4):
        w = COUNTS[i : min(stop, i + 4)]
        mean = w @ MEANS / len(MEANS)
        outer = (w @ SECONDS).reshape(-1, 768, 768) / len(MEANS)
        outer -= mean[:, :, None] * mean[:, None, :]
        for covariance in outer:
            eigen = np.maximum(
                0, eigvalsh(covariance, check_finite=False, driver="evd", overwrite_a=True)
            )
            eigen = eigen[eigen >= 1e-8 * eigen[-1]]
            variance = eigen.sum() * N / (N - 1) / len(covariance)
            prob = eigen[eigen > 0] / eigen.sum()
            result.append([np.exp(-(prob * np.log(prob)).sum()) / len(covariance), variance])
    return start, np.array(result)


def main(arm, epoch):
    global COUNTS, MEANS, SECONDS, N
    path = (
        AN / "temporal_toybox/frozen_pooled.npy"
        if arm == "frozen"
        else OUT / f"{arm}_{epoch}_features.npy"
    )
    lock = json.loads((AN / "selective_seed0/dev_lock.json").read_text())
    ids = lock["pose_indices"]
    z = np.load(path, mmap_mode="r")[ids].astype("d")
    z /= np.maximum(np.linalg.norm(z, axis=2, keepdims=True), 1e-20)
    n, k, d = z.shape
    N = n * k
    MEANS = z.mean(1)
    SECONDS = (z.transpose(0, 2, 1) @ z / k).reshape(n, -1)
    ix = np.random.default_rng(0).integers(0, n, (10000, n))
    COUNTS = np.array([np.bincount(row, minlength=n) for row in ix], dtype="d")
    result = np.empty((10000, 2), "d")
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(14) as pool:
        for start, rows in pool.imap_unordered(
            block, [(i, min(10000, i + 40)) for i in range(0, 10000, 40)]
        ):
            result[start : start + len(rows)] = rows
    assert np.isfinite(result).all()
    with (OUT / f"{arm}_{epoch}_spectrum.npy").open("xb") as file:
        np.save(file, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["frozen", "vsr", "geometry_control"])
    p.add_argument("epoch", type=int)
    args = p.parse_args()
    main(args.arm, args.epoch)
