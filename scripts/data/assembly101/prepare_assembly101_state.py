"""Prepare Assembly101 triplets from held object states.

This keeps the locked split, the 16,000 fit quota, and the 4 second negative.
The correspondence spread is recorded as a measured spread, not as a bound on
the true synchronization error. The script can be stopped and started again:
a finished recording is not scanned twice. It does not train.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_assembly101_state import RECORDING, scan_recording  # noqa: E402
from prepare_assembly101_rgb import (  # noqa: E402
    decode_indices,
    decode_indices_sparse,
    grouped,
    load_manifest,
    verify_sources,
)
from smoothie.data.assembly101 import (  # noqa: E402
    CAMERAS,
    DIAGNOSTIC_RECORDINGS,
    FIT_QUOTA,
    REVISION,
    diagnostic_coverage,
    pair_and_sign,
    recording_order,
    select_times,
    stratum_of,
    view_window,
)
from smoothie.data.assembly101_state import extra_fit_recordings, progress_bar, published_cache_issue, triplet_image_issue  # noqa: E402

MANIFEST = ROOT / "scripts" / "data" / "assembly101" / "assembly101_rgb_manifest.json"
STATE_SCAN_VERSION = 3
CHECK_FIT_COUNT = 3


def partial_path(cache: Path, recording: str) -> Path:
    return cache / "state_partial" / f"{recording}.json"


def source_stat(videos: Path, recording: str) -> dict[str, dict] | None:
    stats = {}
    for camera in CAMERAS:
        path = videos / "recordings" / recording / camera
        if not path.exists():
            return None
        info = path.stat()
        stats[camera] = {"bytes": int(info.st_size), "mtime_ns": int(info.st_mtime_ns)}
    return stats


def partial_reusable(saved: dict, files: dict, role: str, stats: dict | None) -> bool:
    if saved.get("scan_version") != STATE_SCAN_VERSION or saved.get("status") != "ready":
        return False
    if saved.get("sources_verified") is not True or saved.get("role") != role:
        return False
    if saved.get("correspondence_spread_is_sync_error_bound") is not False:
        return False
    if stats is None:
        return False
    saved_sha = saved.get("sha256") or {}
    saved_bytes = saved.get("bytes") or {}
    saved_stat = saved.get("source_stat") or {}
    for camera, row in files.items():
        if saved_sha.get(camera) != row["sha256"] or saved_bytes.get(camera) != row["bytes"]:
            return False
        current = stats.get(camera) or {}
        recorded = saved_stat.get(camera) or {}
        if current.get("bytes") != row["bytes"] or current.get("mtime_ns") != recorded.get("mtime_ns"):
            return False
    triplets = saved.get("triplets")
    eligible = saved.get("eligible")
    if not isinstance(triplets, list) or not isinstance(eligible, dict):
        return False
    if saved.get("selected_triplets") != len(triplets):
        return False
    if set(eligible) != {str(item.get("t")) for item in triplets}:
        return False
    recording = saved.get("recording")
    for item in triplets:
        try:
            second = int(item["t"])
            stratum = int(item["stratum"])
            pair, sign = pair_and_sign(stratum)
        except (KeyError, TypeError, ValueError):
            return False
        if stratum != stratum_of(recording, second) or int(eligible[str(second)]) != stratum:
            return False
        if (item.get("anchor"), item.get("other"), item.get("sign")) != (pair[0], pair[1], sign):
            return False
        for key in ("anchor_frame", "positive_frame", "negative_frame"):
            if not isinstance(item.get(key), int) or item[key] < 0:
                return False
    return True


def load_partial(cache: Path, recording: str, record: dict, videos: Path) -> dict | None:
    path = partial_path(cache, recording)
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text())
    except json.JSONDecodeError:
        saved = None
    if saved is None or not partial_reusable(saved, record["files"], record["role"], source_stat(videos, recording)):
        stale = path.with_name(path.stem + ".stale.json")
        path.replace(stale)
        return None
    saved["eligible"] = {int(second): int(stratum) for second, stratum in saved["eligible"].items()}
    return saved


def save_partial(cache: Path, record: dict, scanned: dict, stats: dict) -> dict:
    payload = {
        "scan_version": STATE_SCAN_VERSION,
        "status": "ready",
        "recording": scanned["recording"],
        "role": record["role"],
        "sources_verified": True,
        "source_stat": stats,
        "sha256": {camera: record["files"][camera]["sha256"] for camera in CAMERAS},
        "bytes": {camera: record["files"][camera]["bytes"] for camera in CAMERAS},
        "width": scanned["width"],
        "height": scanned["height"],
        "eligible": {str(item["t"]): int(item["stratum"]) for item in scanned["triplets"]},
        "triplets": scanned["triplets"],
        "selected_triplets": scanned["selected_triplets"],
        "rejected_cross_state": scanned["rejected_cross_state"],
        "rejected_negative": scanned["rejected_negative"],
        "rejected_duplicate": scanned["rejected_duplicate"],
        "cameras_without_correspondence": scanned["cameras_without_correspondence"],
        "correspondence_spread_is_sync_error_bound": False,
        "meets_existing_timing_rule": False,
        "training_allowed": False,
        "elapsed_seconds": scanned["elapsed_seconds"],
    }
    path = partial_path(cache, scanned["recording"])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload, indent=None)
    payload["eligible"] = {int(second): int(stratum) for second, stratum in payload["eligible"].items()}
    return payload


def scan_names(recordings: dict[str, dict], recording: str | None, check_fit: bool) -> list[str]:
    if recording is not None:
        if recording not in recordings:
            raise SystemExit(f"recording is not in the locked manifest: {recording}")
        return [recording]
    if check_fit:
        fit = recording_order([name for name, record in recordings.items() if record["role"] == "fit"])
        return extra_fit_recordings(fit, RECORDING, CHECK_FIT_COUNT)
    return recording_order(list(recordings))


def scan_job(spec: tuple) -> dict:
    """One recording in a worker process. The three cameras are decoded together."""
    videos, cache, name, record = spec
    videos = Path(videos)
    paths = {camera: videos / "recordings" / name / camera for camera in CAMERAS}
    verify_sources(paths, record["files"])
    found = scan_recording(videos, name)
    return save_partial(Path(cache), record, found, source_stat(videos, name))


def scan_all(videos: Path, cache: Path, recordings: dict[str, dict], names: list[str], workers: int = 1) -> tuple[dict[str, dict], int]:
    """Scan recordings. workers=1 keeps a single disk stream group for an external hard disk."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    scanned: dict[str, dict] = {}
    resumed = 0
    pending = []
    started = time.perf_counter()
    total = len(names)
    done = 0
    for name in names:
        loaded = load_partial(cache, name, recordings[name], videos)
        if loaded is None:
            pending.append(name)
            continue
        scanned[name] = loaded
        resumed += 1
        done += 1
        print(progress_bar(done, total, time.perf_counter() - started), "resumed", name, loaded["selected_triplets"], flush=True)
    if workers == 1:
        for name in pending:
            paths = {camera: videos / "recordings" / name / camera for camera in CAMERAS}
            verify_sources(paths, recordings[name]["files"])
            found = scan_recording(videos, name, log=lambda message: print(" ", message, flush=True))
            saved = save_partial(cache, recordings[name], found, source_stat(videos, name))
            scanned[name] = saved
            done += 1
            print(progress_bar(done, total, time.perf_counter() - started), "scanned", name, saved["selected_triplets"], flush=True)
        return scanned, resumed
    specs = [(str(videos), str(cache), name, recordings[name]) for name in pending]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(scan_job, spec) for spec in specs]
        for future in as_completed(futures):
            saved = future.result()
            scanned[saved["recording"]] = saved
            done += 1
            print(progress_bar(done, total, time.perf_counter() - started), "scanned", saved["recording"], saved["selected_triplets"], flush=True)
    return scanned, resumed


def index_matches(index: list[dict], fit_rows: list[dict], diagnostic: dict) -> bool:
    """The stored rows are the selected triplets, in that order, with three distinct frame slots."""
    fit_index = [row for row in index if row.get("split") == "fit"]
    if [(row["recording"], row["t"], row["stratum"]) for row in fit_index] != [
        (row["recording"], row["t"], row["stratum"]) for row in fit_rows
    ]:
        return False
    diagnostic_rows = []
    for name, rows in diagnostic["recordings"].items():
        for row in rows:
            diagnostic_rows.append((name, row["t"], row["stratum"]))
    diagnostic_index = [row for row in index if row.get("split") == "diagnostic"]
    if [(row["recording"], row["t"], row["stratum"]) for row in diagnostic_index] != diagnostic_rows:
        return False
    if any(row.get("split") not in {"fit", "diagnostic"} for row in index):
        return False
    slots = []
    for row in index:
        if row["stratum"] != stratum_of(row["recording"], int(row["t"])) or len(row.get("frames") or []) != 3:
            return False
        slots.extend(row["frames"])
    return slots == list(range(len(slots)))


def clear_published(cache: Path) -> None:
    """Drop a previous training set so an interrupted run cannot be loaded."""
    for name in (
        "frames.npy",
        "frame_index.json",
        "quality_report.json",
        "human_review_sheet.json",
        "frames.partial.npy",
        "frame_index.json.tmp",
        "quality_report.json.tmp",
    ):
        path = cache / name
        if path.exists():
            path.unlink()


def write_json(path: Path, payload, *, indent: int | None = 2) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=indent) + "\n")
    temporary.replace(path)


def extract_selected(
    videos: Path,
    cache: Path,
    recordings: dict,
    fit_rows: list[dict],
    diagnostic: dict,
    scanned: dict[str, dict],
    full_extract: bool = False,
    frames_path: Path | None = None,
    index_path: Path | None = None,
) -> int:
    """Store the selected 224 frames. Frame numbers come from the state scan, not from a shared clock."""
    lookup = {}
    for name, saved in scanned.items():
        for item in saved["triplets"]:
            lookup[(name, int(item["t"]))] = item
    entries = [("fit", row) for row in fit_rows]
    for name, rows in diagnostic["recordings"].items():
        for row in rows:
            entries.append(("diagnostic", row))
    plans = []
    needed: dict[str, list[set[int]]] = {}
    for split, row in entries:
        item = lookup[(row["recording"], int(row["t"]))]
        cameras = (
            int(item["anchor"]),
            int(item["other"]),
            int(item["other"]),
            int(item["anchor"]),
        )
        picks = (
            int(item["anchor_frame"]),
            int(item["positive_frame"]),
            int(item["negative_frame"]),
            int(item["anchor_future_frame"]),
        )
        for camera_index, frame_index in zip(cameras, picks):
            needed.setdefault(row["recording"], [set(), set(), set()])[camera_index].add(frame_index)
        plans.append({"split": split, "row": row, "cameras": cameras, "picks": picks})
    grouped_plans: dict[str, list[dict]] = {}
    for plan in plans:
        grouped_plans.setdefault(plan["row"]["recording"], []).append(plan)
    kept = []
    removed = {"hidden": 0, "hands": 0}
    for name, group in grouped_plans.items():
        meta = scanned[name]
        paths = {camera: videos / "recordings" / name / camera for camera in CAMERAS}
        per_camera = needed[name]
        reader = decode_indices if full_extract else decode_indices_sparse

        def read_camera(camera: int) -> dict[int, np.ndarray]:
            if not per_camera[camera]:
                return {}
            window = view_window(camera, int(meta["width"][camera]), int(meta["height"][camera]))
            return reader(paths[CAMERAS[camera]], per_camera[camera], int(meta["width"][camera]), int(meta["height"][camera]), window)

        with ThreadPoolExecutor(max_workers=3) as pool:
            decoded = list(pool.map(read_camera, range(3)))
        for plan in group:
            images = [decoded[camera][frame] for camera, frame in zip(plan["cameras"], plan["picks"])]
            issue = triplet_image_issue(images[0], images[3], images[1], images[2])
            if issue:
                removed[issue] += 1
                continue
            kept.append((plan, images[:3]))
    count = len(kept) * 3
    frames = np.lib.format.open_memmap(
        frames_path or (cache / "frames.npy"), mode="w+", dtype=np.uint8, shape=(count, 224, 224, 3)
    )
    index = []
    cursor = 0
    for plan, images in kept:
        slots = []
        for image in images:
            frames[cursor] = image
            slots.append(cursor)
            cursor += 1
        row = plan["row"]
        index.append(
            {
                "split": plan["split"],
                "recording": row["recording"],
                "t": row["t"],
                "stratum": row["stratum"],
                "frames": slots,
                "role": recordings[row["recording"]]["role"],
            }
        )
    frames.flush()
    del frames
    destination = index_path or (cache / "frame_index.json")
    write_json(destination, index)
    write_json(
        destination.with_name("image_filter.json"),
        {"kept": len(kept), "removed_hidden": removed["hidden"], "removed_hands": removed["hands"]},
    )
    return cursor


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Assembly101 state-stable triplets. Does not train.")
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--recording", default=None)
    parser.add_argument("--check-fit", action="store_true", help="Scan the three fit recordings that follow the pilot in the locked order.")
    parser.add_argument("--workers", type=int, default=1, help="Recordings at once. Keep 1 on an external hard disk; each recording already decodes its three cameras together.")
    parser.add_argument("--full-extract", action="store_true", help="Read every frame again when saving the 224 images. The default seeks to the keyframe groups that contain the selected frames.")
    args = parser.parse_args()
    if args.recording is not None and args.check_fit:
        raise SystemExit("choose one recording or the predetermined fit check, not both")
    manifest = load_manifest(args.manifest)
    recordings = grouped(manifest)
    names = scan_names(recordings, args.recording, args.check_fit)
    if args.recording is None and not args.check_fit:
        args.cache.mkdir(parents=True, exist_ok=True)
        clear_published(args.cache)
    started = time.perf_counter()
    scanned, resumed = scan_all(args.videos, args.cache, recordings, names, args.workers)
    elapsed = time.perf_counter() - started
    if args.recording is not None or args.check_fit:
        summary = {
            "recordings": [
                {
                    "recording": name,
                    "role": recordings[name]["role"],
                    "selected_triplets": scanned[name]["selected_triplets"],
                    "rejected_cross_state": scanned[name]["rejected_cross_state"],
                    "rejected_negative": scanned[name]["rejected_negative"],
                    "cameras_without_correspondence": scanned[name]["cameras_without_correspondence"],
                }
                for name in names
            ],
            "resumed": resumed,
            "elapsed_seconds": elapsed,
            "correspondence_spread_is_sync_error_bound": False,
            "training_allowed": False,
            "full_preprocess_started": False,
        }
        args.cache.mkdir(parents=True, exist_ok=True)
        (args.cache / "check_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        return
    diagnostic_names = [name for name, record in recordings.items() if record["role"] == "diagnostic"]
    eligible = {"fit": {}, "diagnostic": {}}
    for name, saved in scanned.items():
        eligible[saved["role"]][name] = saved["eligible"]
    fit = select_times(eligible["fit"], FIT_QUOTA)
    diagnostic = diagnostic_coverage(diagnostic_names, eligible["diagnostic"])
    report = {
        "revision": REVISION,
        "selection": "stable-state",
        "training_allowed": False,
        "correspondence_spread_is_sync_error_bound": False,
        "meets_existing_timing_rule": False,
        "fit_complete": fit["complete"],
        "fit_selected": len(fit["selected"]),
        "diagnostic_complete": diagnostic["complete"],
        "diagnostic_empty": diagnostic["empty"],
        "diagnostic_missing": diagnostic["missing"],
        "diagnostic_expected": DIAGNOSTIC_RECORDINGS,
        "diagnostic_selected": sum(len(rows) for rows in diagnostic["recordings"].values()),
        "resumed_recordings": resumed,
        "elapsed_seconds": elapsed,
        "timecode_mask_verified": False,
        "human_review": {"sync_visibility_failures": None, "state_difference_confirmed": None, "passed": False},
    }
    args.cache.mkdir(parents=True, exist_ok=True)
    if fit["complete"] and diagnostic["complete"]:
        partial_frames = args.cache / "frames.partial.npy"
        partial_index = args.cache / "frame_index.json.tmp"
        report["frames_written"] = extract_selected(
            args.videos,
            args.cache,
            recordings,
            fit["selected"],
            diagnostic,
            scanned,
            args.full_extract,
            partial_frames,
            partial_index,
        )
        index = json.loads(partial_index.read_text())
        if not index_matches(index, fit["selected"], diagnostic):
            partial_frames.unlink(missing_ok=True)
            partial_index.unlink(missing_ok=True)
            report["fit_complete"] = False
            report["frames_written"] = 0
            report["stop_reason"] = "the saved frame index did not match the selected triplets"
        else:
            partial_frames.replace(args.cache / "frames.npy")
            partial_index.replace(args.cache / "frame_index.json")
            review = [
                {"recording": row["recording"], "t": row["t"], "stratum": row["stratum"], "frames": row["frames"]}
                for row in index
                if row["split"] == "fit"
            ][:100]
            write_json(
                args.cache / "human_review_sheet.json",
                {"triplets": review, "sync_visibility_failures_max": 5, "state_difference_confirmed_min": 80},
            )
    else:
        report["frames_written"] = 0
        report["stop_reason"] = "fit quota or diagnostic coverage was not met; partial frames were not kept"
    write_json(args.cache / "quality_report.json", report)
    if report["fit_complete"] and report["diagnostic_complete"]:
        issue = published_cache_issue(args.cache, report)
        if issue:
            for name in ("frames.npy", "frame_index.json", "human_review_sheet.json"):
                path = args.cache / name
                if path.exists():
                    path.unlink()
            report["fit_complete"] = False
            report["frames_written"] = 0
            report["stop_reason"] = issue
            write_json(args.cache / "quality_report.json", report)
    (args.cache / "fit_selection.json").write_text(json.dumps(fit, indent=2) + "\n")
    (args.cache / "diagnostic_selection.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    print(json.dumps({"training_allowed": False, "fit_selected": report["fit_selected"], "resumed": resumed, "elapsed_seconds": elapsed}))


if __name__ == "__main__":
    main()
