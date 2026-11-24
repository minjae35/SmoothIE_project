"""Compare one-GPU and two-GPU evaluation encoding. Read-only on checkpoints and selection."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_constrained_whole import load_eval_images  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    DEVICE,
    SELECTION,
    build_models,
    load_manifest,
    score_method,
    write_json,
)
from smoothie.engine.parallel_encode import encode_cls_rows, encode_uniform_rows  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "constrained_whole"
GUARDED = (
    SELECTION,
    OUT / "checkpoint_step500.pt",
    OUT / "checkpoint_step250.pt",
    ROOT / "outputs" / "smoothie_analysis" / "whole_partial" / "whole_whole_step500.pt",
    ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter" / "checkpoint_00500.pt",
    ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "checkpoint.pt",
)
METRICS = ("d5", "d5_p95", "d90", "rank", "variance", "map", "recall_at_1")
SPEED_SPINS = 24


def fingerprint(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def subset_bundle(bundle, spin_ids: set[str]):
    images, order, meta, closed, queries, query_spins, query_families, gallery_spins, gallery_families = bundle
    keep = [index for index, (spin_id, _azimuth) in enumerate(order) if spin_id in spin_ids]
    image_rows = [images[index] for index in keep]
    order_rows = [order[index] for index in keep]
    meta_rows = {spin_id: meta[spin_id] for spin_id in spin_ids}
    closed_rows = {spin_id: closed[spin_id] for spin_id in spin_ids}
    query_keep = [index for index, spin_id in enumerate(query_spins) if spin_id in spin_ids]
    return (
        image_rows,
        order_rows,
        meta_rows,
        closed_rows,
        [queries[index] for index in query_keep],
        [query_spins[index] for index in query_keep],
        [query_families[index] for index in query_keep],
        [gallery_spins[index] for index in keep],
        [gallery_families[index] for index in keep],
    )


def sample_gpus(stop: threading.Event, bucket: list[dict]) -> None:
    while not stop.is_set():
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        sample = []
        for line in output.strip().splitlines():
            index, util, memory = [part.strip() for part in line.split(",")]
            sample.append({"index": int(index), "utilization": int(util), "memory_mib": int(memory)})
        bucket.append({"gpus": sample})
        stop.wait(0.25)


def timed(label: str, function):
    stop = threading.Event()
    samples: list[dict] = []
    thread = threading.Thread(target=sample_gpus, args=(stop, samples))
    thread.start()
    started = time.perf_counter()
    try:
        value = function()
    finally:
        stop.set()
        thread.join()
    elapsed = time.perf_counter() - started
    utils = {0: [], 1: []}
    for sample in samples:
        for gpu in sample["gpus"]:
            utils.setdefault(gpu["index"], []).append(gpu["utilization"])
    summary = {}
    for index, values in utils.items():
        if values:
            summary[str(index)] = {"samples": len(values), "mean_utilization": float(np.mean(values)), "max_utilization": int(np.max(values))}
    return value, {"label": label, "seconds": elapsed, "frames_per_second": None, "gpus": summary}


def feature_delta(left: np.ndarray, right: np.ndarray) -> dict:
    gap = np.abs(left - right)
    return {"max_abs": float(gap.max()), "mean_abs": float(gap.mean()), "allclose_1e6": bool(np.allclose(left, right, rtol=1e-6, atol=1e-6))}


def metric_delta(left: dict, right: dict) -> dict:
    return {metric: abs(float(left[metric]) - float(right[metric])) for metric in METRICS}


def main() -> None:
    before = {str(path): fingerprint(path) for path in GUARDED}
    if torch.cuda.device_count() < 2:
        raise RuntimeError("the equivalence check needs two CUDA devices")
    manifest = load_manifest()
    full = load_eval_images(manifest)
    spin_order = []
    for spin_id, _azimuth in full[1]:
        if spin_id not in spin_order:
            spin_order.append(spin_id)
    chosen = set(spin_order[:SPEED_SPINS])
    bundle = subset_bundle(full, chosen)
    images, queries = bundle[0], bundle[4]
    del full
    model, _classifier = build_models(len(manifest["class_names"]), torch.device(DEVICE))
    model.eval()
    encode_cls_rows(model, images[:64], devices=["cuda:0"])

    def single():
        return encode_cls_rows(model, images, devices=["cuda:0"])

    def paired():
        return encode_cls_rows(model, images, devices=["cuda:0", "cuda:1"])

    def single_views():
        return encode_uniform_rows(model, images, devices=["cuda:0"])

    def paired_views():
        return encode_uniform_rows(model, images, devices=["cuda:0", "cuda:1"])

    one, one_time = timed("cls_1gpu", single)
    two, two_time = timed("cls_2gpu", paired)
    one_views, one_view_time = timed("uniform_1gpu", single_views)
    two_views, two_view_time = timed("uniform_2gpu", paired_views)
    for timing, count in ((one_time, len(images)), (two_time, len(images)), (one_view_time, len(images)), (two_view_time, len(images))):
        timing["frames"] = count
        timing["frames_per_second"] = count / timing["seconds"]

    query_one = encode_cls_rows(model, queries, devices=["cuda:0"])
    query_two = encode_cls_rows(model, queries, devices=["cuda:0", "cuda:1"])
    query_view_one = encode_uniform_rows(model, queries, devices=["cuda:0"])
    query_view_two = encode_uniform_rows(model, queries, devices=["cuda:0", "cuda:1"])
    _images, order, meta, closed, _queries, query_spins, query_families, gallery_spins, gallery_families = bundle
    score_args = (order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, None, None)
    score_one, _retrieval_one, _geometry_one = score_method("frozen", one, query_one, *score_args)
    score_two, _retrieval_two, _geometry_two = score_method("frozen", two, query_two, *score_args)
    view_one, _view_retrieval_one, _view_geometry_one = score_method("uniform_5view", one_views, query_view_one, *score_args)
    view_two, _view_retrieval_two, _view_geometry_two = score_method("uniform_5view", two_views, query_view_two, *score_args)
    report = {
        "training": False,
        "official_eval": False,
        "spins": len(chosen),
        "frames": len(images),
        "queries": len(queries),
        "cls": {"features": feature_delta(one, two), "metrics": metric_delta(score_one, score_two), "timing": [one_time, two_time]},
        "uniform_5view": {
            "features": feature_delta(one_views, two_views),
            "metrics": metric_delta(view_one, view_two),
            "timing": [one_view_time, two_view_time],
        },
    }
    write_json(OUT / "parallel_encode_check.json", report)
    after = {str(path): fingerprint(path) for path in GUARDED}
    if after != before:
        raise RuntimeError("selection.json or a checkpoint changed")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
