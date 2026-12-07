"""Final Stage 1 evaluation. The protocol file is the locked configuration.

This does not train, does not edit selection.json, and does not retune after
seeing test scores. ABO and CORe50 test open only after the development
tie check has been written.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "data" / "abo"))

from eval_frozen_baseline import (  # noqa: E402
    OFFSETS,
    OUTPUT,
    ROI_AZIMUTHS,
    appearance_change,
    change_bin,
    degree_of,
    load_edges,
)
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import SELECTION, encode_numpy, uniform_average  # noqa: E402
from prepare_abo import fetch_image, load_spins, process_spin  # noqa: E402
from smoothie.data.abo import (  # noqa: E402
    CANVAS,
    MIN_SMALL_PAIRS,
    MIN_TRIPLETS,
    NEAR_STATIC,
    crop_square,
    endpoint_triplets,
    fit_white_canvas,
    foreground_mask,
    occupancy,
    view_is_truncated,
)
from smoothie.data.core50 import (  # noqa: E402
    DEV_CATEGORIES,
    DEV_GALLERY_SESSION,
    DEV_QUERY_SESSIONS,
    TEST_CATEGORIES,
    TEST_GALLERY_SESSION,
    TEST_QUERY_SESSIONS,
    assert_development,
    development_protocol,
)
from smoothie.data.store import geometry_eligible, small_pair_count  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.metrics.identity import same_category_auroc  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores, retrieval_scores_tie_aware  # noqa: E402
from smoothie.metrics.smoothness import group_equal_smoothness  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "task3_final"
PROTOCOL = ROOT / "configs" / "task3_final.json"
SPLIT = ROOT / "outputs" / "abo_prep" / "split.json"
TERTILES = ROOT / "outputs" / "abo_prep" / "train_tertiles.json"
SPINS = Path("/tmp/abo_meta/spins.csv.gz")
BASELINE = ROOT / "outputs" / "frozen_baseline"
DRAWS = 2000
SEED = 0
METHODS = ("frozen", "frozen_5view", "proposed", "control")
PATCH = 14


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_lock() -> dict:
    protocol = json.loads(PROTOCOL.read_text())
    if protocol.get("name") != "task3_final" or not protocol.get("locked_before_test_images"):
        raise RuntimeError("the final protocol is not locked")
    if (SELECTION.stat().st_size) != protocol["selection_bytes"]:
        raise RuntimeError("selection.json size changed")
    for name in ("proposed", "control"):
        path = ROOT / protocol["models"][name]["checkpoint"]
        if sha256(path) != protocol["models"][name]["sha256"]:
            raise RuntimeError(f"{name} checkpoint does not match the locked hash")
    return protocol


def bounds(reference: dict, candidate: dict) -> dict:
    keys = sorted(set(reference) & set(candidate))
    if len(keys) < 2:
        raise RuntimeError("a paired interval needs at least two units")
    left = np.asarray([reference[key] for key in keys], dtype=np.float64)
    right = np.asarray([candidate[key] for key in keys], dtype=np.float64)
    draw = np.random.default_rng(SEED).integers(0, len(keys), size=(DRAWS, len(keys)))
    delta = right[draw].mean(axis=1) - left[draw].mean(axis=1)
    low, high = np.quantile(delta, [0.025, 0.975])
    return {
        "units": len(keys),
        "point": float(right.mean() - left.mean()),
        "ci95": [float(low), float(high)],
        "lower95_one_sided": float(np.quantile(delta, 0.05)),
        "upper95_one_sided": float(np.quantile(delta, 0.95)),
    }


def development_tie_check() -> None:
    destination = OUT / "development_tie_check.json"
    if destination.exists():
        return
    from eval_frozen_baseline import DEV_OBJECTS, _load_features

    manifest = json.loads((BASELINE / "core50_manifest.json").read_text())
    frames = manifest["frames"]
    if {row["category"] for row in frames} != set(DEV_CATEGORIES):
        raise RuntimeError("the tie check was pointed at a non-development cache")
    if {row["session"] for row in frames} != {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS}:
        raise RuntimeError("the tie check was pointed at a non-development session")
    protocol = development_protocol()
    assert_development(protocol)
    features = _load_features(BASELINE / "features" / "dinov2_vitb14" / "core50.npz")
    gallery = [row for row in frames if row["session"] == DEV_GALLERY_SESSION]
    gallery_features = np.stack([features[row["frame"]] for row in gallery])
    gallery_ids = [row["object_id"] for row in gallery]
    compared = {}
    for session in DEV_QUERY_SESSIONS:
        queries, ids = [], []
        for row in frames:
            if row["session"] == session:
                queries.append(features[row["frame"]])
                ids.append(row["object_id"])
        query = np.stack(queries)
        old = retrieval_scores(query, ids, gallery_features, gallery_ids)
        new = retrieval_scores_tie_aware(query, ids, gallery_features, gallery_ids)
        compared[str(session)] = {"existing": old, "tie_aware": new}
    write_json(destination, {"split": "development", "model": "frozen_dinov2", "full_gallery_by_session": compared})
    progress("development_tie_check")


def measure_abo() -> None:
    destination = OUT / "abo_test_records.jsonl"
    spins = load_spins(SPINS)
    groups = [group for group in json.loads(SPLIT.read_text())["groups"] if group["split"] == "test"]
    if destination.exists():
        done = sum(1 for line in destination.open() if line.strip())
        if done >= len(groups):
            progress("abo_measured", resumed=True, records=done)
            return
        destination.unlink()
    tasks = []
    for group in groups:
        spin_id = group["spin_ids"][0]
        views = spins.get(spin_id)
        if not views:
            raise RuntimeError("a test spin is missing from the saved spin table")
        tasks.append(
            {
                "spin_id": spin_id,
                "group_id": group["group_id"],
                "split": "test",
                "product_type": group["product_type"],
                "views": views,
            }
        )
    progress("abo_measure", groups=len(tasks))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as handle:
        with ProcessPoolExecutor(max_workers=16) as pool:
            for index, record in enumerate(pool.map(process_spin, tasks), start=1):
                handle.write(json.dumps(record) + "\n")
                if index % 50 == 0 or index == len(tasks):
                    handle.flush()
                    progress("abo_measure", done=index, total=len(tasks))


def eligible_records() -> list[dict]:
    low, high = load_edges()
    kept = []
    with (OUT / "abo_test_records.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("status") != "ok" or record.get("split") != "test":
                continue
            small = small_pair_count(record.get("pairs", []), low, high)
            triplets = int(record.get("triplets") or 0)
            if geometry_eligible(small, triplets):
                record["small_pairs"] = small
                kept.append(record)
    if len(kept) < 30:
        raise RuntimeError(f"test eligible groups {len(kept)} are below the stage floor of 30")
    return kept


def _content_box(width: int, height: int) -> tuple[int, int, int, int]:
    scale = CANVAS / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    left = (CANVAS - new_w) // 2
    top = (CANVAS - new_h) // 2
    return left, top, left + new_w, top + new_h


def cache_one(record: dict) -> str:
    spin_id = record["spin_id"]
    cache = OUT / "abo_cache"
    cache.mkdir(parents=True, exist_ok=True)
    json_path = cache / f"{spin_id}.json"
    npz_path = cache / f"{spin_id}.npz"
    if npz_path.exists() and json_path.exists():
        return spin_id
    low, high = load_edges()
    origin_x, origin_y, side = (float(value) for value in record["square"])
    views = {}
    for view in record["views_meta"]:
        image = fetch_image(view["path"])
        canvas = fit_white_canvas(image)
        rgb = np.asarray(canvas)
        mask = foreground_mask(rgb)
        content = _content_box(view["width"], view["height"])
        truncated = mask_bbox_fail(mask, content)
        crop = np.asarray(crop_square(canvas, origin_x, origin_y, side), dtype=np.uint8)
        crop_mask = foreground_mask(crop)
        views[int(view["azimuth"])] = {
            "passed": (not truncated) and bool(crop_mask.any()) and occupancy(crop_mask) >= 0.05,
            "crop": crop,
        }
    stored_valid = {
        (int(pair["a0"]), int(pair["a1"])): pair
        for pair in record["pairs"]
        if pair.get("valid") and pair.get("change") is not None
    }
    passed = {azimuth for azimuth, view in views.items() if view["passed"]}
    passed.update(azimuth for pair in stored_valid for azimuth in pair)
    pairs = []
    for offset, step in OFFSETS.items():
        for start in range(72):
            left, right = start, (start + step) % 72
            if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS or left not in passed or right not in passed:
                continue
            if offset == 5 and (left, right) in stored_valid:
                change = float(stored_valid[(left, right)]["change"])
                valid = True
                near = bool(stored_valid[(left, right)].get("near_static")) or change <= NEAR_STATIC
            elif offset == 5:
                continue
            else:
                measured = appearance_change(views[left]["crop"], foreground_mask(views[left]["crop"]), views[right]["crop"], foreground_mask(views[right]["crop"]))
                valid, change, near = bool(measured["valid"]), measured["change"], bool(measured["near_static"])
            if not valid or change is None or near:
                continue
            name = change_bin(float(change), low, high)
            if name == "near_static":
                continue
            pairs.append({"a": degree_of(left), "b": degree_of(right), "offset": offset, "bin": name, "key_a": f"{spin_id}:{left}", "key_b": f"{spin_id}:{right}"})
    triplets = []
    valid_steps = {(int(pair["a0"]), int(pair["a1"])) for pair in record["pairs"] if pair.get("valid")}
    for first, second, third in endpoint_triplets(range(72)):
        if (first, second) in valid_steps and (second, third) in valid_steps:
            triplets.append({"keys": [f"{spin_id}:{first}", f"{spin_id}:{second}", f"{spin_id}:{third}"]})
    images, azimuths = [], []
    for azimuth, view in sorted(views.items()):
        if azimuth in passed and azimuth not in ROI_AZIMUTHS:
            images.append(view["crop"])
            azimuths.append(azimuth)
    np.savez(npz_path, fixed=np.stack(images), fixed_az=np.asarray(azimuths, dtype=np.int16))
    if not json_path.exists():
        write_json(json_path, {"spin_id": spin_id, "group_id": record["group_id"], "product_type": record["product_type"], "pairs": pairs, "triplets": triplets})
    return spin_id


def mask_bbox_fail(mask: np.ndarray, content: tuple[int, int, int, int]) -> bool:
    return (not mask.any()) or view_is_truncated(mask, content)


def cache_abo() -> None:
    records = eligible_records()
    spins = load_spins(SPINS)
    prepared = []
    for record in records:
        record = dict(record)
        record["views_meta"] = spins[record["spin_id"]]
        prepared.append(record)
    cache = OUT / "abo_cache"
    missing = [record["spin_id"] for record in prepared if not (cache / f"{record['spin_id']}.npz").exists()]
    if missing:
        from smoothie.storage import ensure_free_bytes

        ensure_free_bytes(len(missing) * 10 * 1024 * 1024, "ABO image cache rebuild from local ABO")
        progress("abo_cache", rebuilding=len(missing), kept_json=len(list(cache.glob("*.json"))) if cache.exists() else 0)
    progress("abo_cache", eligible=len(prepared))
    with ProcessPoolExecutor(max_workers=16) as pool:
        for index, _spin in enumerate(pool.map(cache_one, prepared), start=1):
            if index % 25 == 0 or index == len(prepared):
                progress("abo_cache", done=index, total=len(prepared))


def load_student(name: str, device: torch.device) -> BlockStudent:
    model = BlockStudent().to(device).eval()
    if name in {"proposed", "control"}:
        state = torch.load(ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_trainable(state["trainable"])
        model.eval()
    return model


def encode_images(model, device: torch.device, images: list[np.ndarray], five: bool) -> np.ndarray:
    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    if not five:
        return encode_numpy(encode, images)
    chunks = [uniform_average(encode, images[start : start + 128]) for start in range(0, len(images), 128)]
    return np.concatenate(chunks)


def score_abo() -> None:
    if (OUT / "abo_test.json").exists():
        return
    metas = [json.loads(path.read_text()) for path in sorted((OUT / "abo_cache").glob("*.json"))]
    missing = [meta["spin_id"] for meta in metas if not (OUT / "abo_cache" / f"{meta['spin_id']}.npz").exists()]
    if missing:
        raise RuntimeError(
            f"{len(missing)} ABO cache images are missing. "
            "cache_abo() rebuilds them from the local ABO images and leaves the existing json sidecars in place."
        )
    images, keys = [], []
    for meta in metas:
        with np.load(OUT / "abo_cache" / f"{meta['spin_id']}.npz") as data:
            frames = np.array(data["fixed"], copy=True)
            azimuths = np.array(data["fixed_az"], copy=True)
        for frame, azimuth in zip(frames, azimuths):
            images.append(frame)
            keys.append(f"{meta['spin_id']}:{int(azimuth)}")
    progress("abo_encode", frames=len(images))
    device = torch.device("cuda:0")
    encoded = {}
    for name in METHODS:
        model = load_student("frozen" if name == "frozen_5view" else name, device)
        encoded[name] = dict(zip(keys, encode_images(model, device, images, name == "frozen_5view")))
        del model
        torch.cuda.empty_cache()
    reports = {}
    per_group = {}
    for name, features in encoded.items():
        groups = []
        scores = {}
        for meta in metas:
            spin = {"pairs": [], "triplets": []}
            for pair in meta["pairs"]:
                left = l2_normalize_rows(features[pair["key_a"]][None])[0]
                right = l2_normalize_rows(features[pair["key_b"]][None])[0]
                spin["pairs"].append({**pair, "distance": float(1.0 - np.dot(left, right))})
            for triplet in meta["triplets"]:
                views = [l2_normalize_rows(features[key][None])[0] for key in triplet["keys"]]
                spin["triplets"].append({"steps": (views[1] - views[0], views[2] - views[1])})
            small = [pair["distance"] for pair in spin["pairs"] if pair["offset"] == 5 and pair["bin"] == "small"]
            if small:
                scores[meta["group_id"]] = float(np.mean(small))
            groups.append({"group_id": meta["group_id"], "spins": [spin]})
        summary = group_equal_smoothness(groups)
        summary.pop("pair_index", None)
        count = min(
            sum(1 for key in features if key.startswith(meta["spin_id"] + ":") and int(key.split(":")[1]) not in ROI_AZIMUTHS)
            for meta in metas
        )
        rows = []
        for meta in metas:
            azimuths = sorted(int(key.split(":")[1]) for key in features if key.startswith(meta["spin_id"] + ":") and int(key.split(":")[1]) not in ROI_AZIMUTHS)
            rows.extend(features[f"{meta['spin_id']}:{azimuth}"] for azimuth in azimuths[:count])
        reports[name] = {"primary_mean_d": summary["primary_mean_d"], "p95": summary["curve"]["5_small"]["p95"], "n_groups": summary["curve"]["5_small"]["n_groups"], "curve": summary["curve"], "collapse": collapse_stats(np.stack(rows)) | {"views_per_spin": count}}
        per_group[name] = scores
    contrasts = {f"{name}_minus_frozen": bounds(per_group["frozen"], per_group[name]) for name in METHODS if name != "frozen"}
    frozen_rank = reports["frozen"]["collapse"]["normalized_effective_rank"]
    frozen_var = reports["frozen"]["collapse"]["mean_variance"]
    for name, report in reports.items():
        report["rank_fraction_of_frozen"] = report["collapse"]["normalized_effective_rank"] / frozen_rank
        report["variance_fraction_of_frozen"] = report["collapse"]["mean_variance"] / frozen_var
    proposed = contrasts["proposed_minus_frozen"]
    screen = {
        "distance_upper_bound_below_zero": proposed["upper95_one_sided"] < 0.0,
        "rank_at_least_90": reports["proposed"]["rank_fraction_of_frozen"] >= 0.90,
        "variance_at_least_90": reports["proposed"]["variance_fraction_of_frozen"] >= 0.90,
    }
    write_json(OUT / "abo_test.json", {"split": "test", "reports": reports, "contrasts_minus_frozen": contrasts, "proposed_screen": screen, "screen_passed": all(screen.values())})
    progress("abo_scored", passed=all(screen.values()))


def contrast_proposed_control() -> None:
    destination = OUT / "abo_proposed_minus_control.json"
    if destination.exists():
        return
    metas = [json.loads(path.read_text()) for path in sorted((OUT / "abo_cache").glob("*.json"))]
    images, keys = [], []
    for meta in metas:
        with np.load(OUT / "abo_cache" / f"{meta['spin_id']}.npz") as data:
            frames = np.array(data["fixed"], copy=True)
            azimuths = np.array(data["fixed_az"], copy=True)
        for frame, azimuth in zip(frames, azimuths):
            images.append(frame)
            keys.append(f"{meta['spin_id']}:{int(azimuth)}")
    device = torch.device("cuda:0")
    encoded = {}
    for name in ("proposed", "control"):
        model = load_student(name, device)
        encoded[name] = dict(zip(keys, encode_images(model, device, images, False)))
        del model
        torch.cuda.empty_cache()
    scores = {}
    for name, features in encoded.items():
        grouped = defaultdict(list)
        for meta in metas:
            for pair in meta["pairs"]:
                if pair["offset"] != 5 or pair["bin"] != "small":
                    continue
                left = l2_normalize_rows(features[pair["key_a"]][None])[0]
                right = l2_normalize_rows(features[pair["key_b"]][None])[0]
                grouped[meta["group_id"]].append(float(1.0 - np.dot(left, right)))
        scores[name] = {key: float(np.mean(values)) for key, values in grouped.items()}
    write_json(destination, {"proposed_minus_control": bounds(scores["control"], scores["proposed"]), "units": "linked product group"})
    progress("abo_control_contrast")


def test_objects() -> dict[int, tuple[int, ...]]:
    return {category: tuple(range((category - 1) * 5 + 1, category * 5 + 1)) for category in TEST_CATEGORIES}


def extract_core(archive: Path) -> None:
    root = Path("/workspace/datasets/CORe50")
    import zipfile

    wanted = set()
    for category, objects in test_objects().items():
        for object_id in objects:
            for session in (TEST_GALLERY_SESSION, *TEST_QUERY_SESSIONS):
                wanted.add((session, object_id))
    with zipfile.ZipFile(archive) as payload:
        for info in payload.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            session = object_id = None
            for part in parts:
                if len(part) >= 2 and part[0] == "s" and part[1:].isdigit():
                    session = int(part[1:])
                if len(part) >= 2 and part[0] == "o" and part[1:].isdigit():
                    object_id = int(part[1:])
            if (session, object_id) not in wanted:
                continue
            destination = root / f"s{session}" / f"o{object_id}" / Path(info.filename).name
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload.read(info))
    for session, object_id in wanted:
        if not any((root / f"s{session}" / f"o{object_id}").glob("*.png")):
            raise RuntimeError(f"missing CORe50 test frames s{session}/o{object_id}")


def core_frames() -> tuple[list[dict], list[np.ndarray]]:
    folders = []
    for category, objects in test_objects().items():
        for object_id in objects:
            for session in (TEST_GALLERY_SESSION, *TEST_QUERY_SESSIONS):
                folder = Path("/workspace/datasets/CORe50") / f"s{session}" / f"o{object_id}"
                paths = sorted(folder.glob("*.png"), key=lambda path: int(path.stem.split("_")[-1]))
                if not paths:
                    raise RuntimeError(f"missing {folder}")
                folders.append((category, object_id, session, paths))
    count = min(len(paths) for *_rest, paths in folders)
    rows, images = [], []
    for category, object_id, session, paths in folders:
        indexes = [int(round(i * (len(paths) - 1) / (count - 1))) for i in range(count)]
        for index in indexes:
            path = paths[index]
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            if rgb.size != (128, 128):
                raise RuntimeError("CORe50 test frame is not the 128 crop")
            frame = np.asarray(rgb.resize((OUTPUT, OUTPUT), Image.Resampling.BICUBIC), dtype=np.uint8)
            key = f"s{session}/o{object_id}/{path.stem}"
            rows.append({"frame": key, "object_id": f"o{object_id}", "session": session, "category": category})
            images.append(frame)
    return rows, images


def object_mean(rows: list[dict], metric: str) -> dict[str, float]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["object_id"]].append(row[metric])
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def per_object_auroc(features: dict[str, np.ndarray], rows: list[dict]) -> dict[str, float]:
    """Same-category cross-session verification, one AUROC per physical object.

    Positives are every pair of frames from two different sessions of that
    object. Each negative is another object in the category, drawn from a
    different session. Pair construction follows cross_sequence_pairs.
    """
    from sklearn.metrics import roc_auc_score

    from smoothie.metrics.identity import paired_cosine

    order = [row["frame"] for row in rows]
    matrix = l2_normalize_rows(np.stack([features[key] for key in order]))
    ids = np.asarray([row["object_id"] for row in rows])
    sessions = np.asarray([str(row["session"]) for row in rows])
    categories = np.asarray([str(row["category"]) for row in rows])
    by_object: dict[str, dict[str, list[int]]] = {}
    indexes_by_category: dict[str, list[int]] = {}
    for index, (object_id, session, category) in enumerate(zip(ids, sessions, categories)):
        by_object.setdefault(object_id, {}).setdefault(session, []).append(index)
        indexes_by_category.setdefault(str(category), []).append(index)
    rng = np.random.default_rng(SEED)
    scores = {}
    for object_id, sequences in by_object.items():
        names = sorted(sequences)
        left_parts = []
        right_parts = []
        for index, left_name in enumerate(names):
            left_index = np.asarray(sequences[left_name], dtype=np.int64)
            for right_name in names[index + 1 :]:
                right_index = np.asarray(sequences[right_name], dtype=np.int64)
                left_parts.append(np.repeat(left_index, len(right_index)))
                right_parts.append(np.tile(right_index, len(left_index)))
        left = np.concatenate(left_parts)
        right = np.concatenate(right_parts)
        category = str(categories[sequences[names[0]][0]])
        category_index = np.asarray(indexes_by_category[category], dtype=np.int64)
        negative = np.empty(len(left), dtype=np.int64)
        left_session = sessions[left]
        for session_name in names:
            chosen = np.flatnonzero(left_session == session_name)
            pool = category_index[(ids[category_index] != object_id) & (sessions[category_index] != session_name)]
            if len(pool) == 0:
                raise RuntimeError(f"{object_id} session {session_name} has no negative pool")
            negative[chosen] = rng.choice(pool, size=len(chosen))
        positive_score = paired_cosine(matrix, left, right)
        negative_score = paired_cosine(matrix, left, negative)
        labels = np.concatenate([np.ones(len(left)), np.zeros(len(left))])
        values = np.concatenate([positive_score, negative_score])
        scores[object_id] = float(roc_auc_score(labels, values))
    return scores


def retrieval_rows(features: dict[str, np.ndarray], rows: list[dict], same_category: bool) -> list[dict]:
    gallery = [row for row in rows if row["session"] == TEST_GALLERY_SESSION]
    by_category = defaultdict(list)
    for row in gallery:
        by_category[row["category"]].append(row)
    members = defaultdict(list)
    for row in rows:
        if row["object_id"] not in members[row["category"]]:
            members[row["category"]].append(row["object_id"])
    scored = []
    queries = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["session"] in TEST_QUERY_SESSIONS:
            queries[row["session"]][row["object_id"]].append(row["frame"])
    for session, objects in queries.items():
        categories = members if same_category else {None: [row["object_id"] for row in gallery]}
        iterator = members.items() if same_category else [(None, [row["object_id"] for row in gallery])]
        for category, object_ids in iterator:
            subset = by_category[category] if same_category else gallery
            if same_category and len(object_ids) < 2:
                continue
            gallery_features = np.stack([features[row["frame"]] for row in subset])
            gallery_ids = [row["object_id"] for row in subset]
            targets = object_ids if same_category else sorted(set(gallery_ids))
            for object_id in targets:
                if object_id not in objects:
                    continue
                query = np.stack([features[frame] for frame in objects[object_id]])
                score = retrieval_scores_tie_aware(query, [object_id] * len(objects[object_id]), gallery_features, gallery_ids)
                scored.append({"session": session, "object_id": object_id, "mAP": score["mAP"], "recall_at_1": score["recall_at_1"]})
    return scored


def encode_method(name: str, images: list[np.ndarray]) -> np.ndarray:
    five = name == "frozen_5view"
    student = "frozen" if five else name
    if torch.cuda.device_count() < 2:
        device = torch.device("cuda:0")
        model = load_student(student, device)
        encoded = encode_images(model, device, images, five)
        del model
        torch.cuda.empty_cache()
        return encoded
    midpoint = len(images) // 2
    pieces = [None, None]

    def run(index: int, device_name: str, part: list[np.ndarray]) -> None:
        device = torch.device(device_name)
        model = load_student(student, device)
        pieces[index] = encode_images(model, device, part, five)
        del model
        torch.cuda.empty_cache()

    import threading

    workers = [threading.Thread(target=run, args=args) for args in ((0, "cuda:0", images[:midpoint]), (1, "cuda:1", images[midpoint:]))]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if pieces[0] is None or pieces[1] is None:
        raise RuntimeError("a CORe50 encoder failed")
    return np.concatenate(pieces)


def score_core(archive: Path) -> None:
    if (OUT / "core50_test.json").exists():
        return
    rows_path = OUT / "core50_rows.json"
    feature_path = OUT / "core50_features.npz"
    if feature_path.exists() and rows_path.exists():
        rows = json.loads(rows_path.read_text())
        with np.load(feature_path) as payload:
            frames = [row["frame"] for row in rows]
            encoded = {name: dict(zip(frames, np.array(payload[name], copy=True))) for name in METHODS}
    else:
        extract_core(archive)
        rows, images = core_frames()
        if {row["category"] for row in rows} != set(TEST_CATEGORIES):
            raise RuntimeError("CORe50 frames left the test categories")
        if {row["session"] for row in rows} != {TEST_GALLERY_SESSION, *TEST_QUERY_SESSIONS}:
            raise RuntimeError("CORe50 frames left the test sessions")
        progress("core_encode", frames=len(images))
        encoded = {}
        saved = {}
        for name in METHODS:
            matrix = encode_method(name, images)
            encoded[name] = dict(zip([row["frame"] for row in rows], matrix))
            saved[name] = matrix.astype(np.float32)
            progress("core_encoded", model=name)
        np.savez(feature_path, **saved)
        write_json(rows_path, rows)
    progress("core_score")
    reports = {}
    contrasts = {}
    cached_rows = {}
    cached_auroc = {}
    for name, features in encoded.items():
        same = retrieval_rows(features, rows, True)
        full = retrieval_rows(features, rows, False)
        cached_rows[name] = (same, full)
        auroc = same_category_auroc(
            np.stack([features[row["frame"]] for row in rows]),
            [row["object_id"] for row in rows],
            [str(row["session"]) for row in rows],
            [str(row["category"]) for row in rows],
            seed=SEED,
        )
        cached_auroc[name] = per_object_auroc(features, rows)
        same_map = object_mean(same, "mAP")
        same_recall = object_mean(same, "recall_at_1")
        full_map = object_mean(full, "mAP")
        reports[name] = {
            "same_category": {"mAP": float(np.mean(list(same_map.values()))), "recall_at_1": float(np.mean(list(same_recall.values())))},
            "full_gallery": {"mAP": float(np.mean(list(full_map.values()))), "recall_at_1": float(np.mean(list(object_mean(full, "recall_at_1").values())))},
            "identity_auroc_global": auroc["identity_auroc"],
            "n_objects": len(same_map),
        }
        progress("core_model_scored", model=name)
    frozen_same, frozen_full = cached_rows["frozen"]
    frozen_auroc = cached_auroc["frozen"]
    for name in METHODS:
        if name == "frozen":
            continue
        same, full = cached_rows[name]
        contrasts[f"{name}_minus_frozen"] = {
            "same_category_mAP": bounds(object_mean(frozen_same, "mAP"), object_mean(same, "mAP")),
            "same_category_recall_at_1": bounds(object_mean(frozen_same, "recall_at_1"), object_mean(same, "recall_at_1")),
            "full_gallery_mAP": bounds(object_mean(frozen_full, "mAP"), object_mean(full, "mAP")),
            "identity_auroc": bounds(frozen_auroc, cached_auroc[name]),
        }
    proposed = contrasts["proposed_minus_frozen"]
    screen = {
        metric: proposed[metric]["lower95_one_sided"] > -0.03
        for metric in ("same_category_mAP", "same_category_recall_at_1", "identity_auroc")
    }
    write_json(OUT / "core50_test.json", {"split": "test", "frames": len(rows), "reports": reports, "contrasts_minus_frozen": contrasts, "proposed_screen": screen, "screen_passed": all(screen.values()), "multiview_object_recognition": "same_category"})
    progress("core_scored", passed=all(screen.values()))


def contrast_core_proposed_control() -> None:
    """Object-paired proposed minus control. Does not change the frozen screen."""
    if (OUT / "core50_proposed_minus_control.json").exists():
        return
    rows = json.loads((OUT / "core50_rows.json").read_text())
    frames = [row["frame"] for row in rows]
    with np.load(OUT / "core50_features.npz") as payload:
        encoded = {name: dict(zip(frames, np.array(payload[name], copy=True))) for name in ("proposed", "control")}
    maps = {}
    for name, features in encoded.items():
        same = retrieval_rows(features, rows, True)
        full = retrieval_rows(features, rows, False)
        maps[name] = {
            "same_mAP": object_mean(same, "mAP"),
            "same_R": object_mean(same, "recall_at_1"),
            "full_mAP": object_mean(full, "mAP"),
            "full_R": object_mean(full, "recall_at_1"),
            "auroc": per_object_auroc(features, rows),
        }
        progress("core_contrast_scored", model=name)
    contrast = {
        "same_category_mAP": bounds(maps["control"]["same_mAP"], maps["proposed"]["same_mAP"]),
        "same_category_recall_at_1": bounds(maps["control"]["same_R"], maps["proposed"]["same_R"]),
        "full_gallery_mAP": bounds(maps["control"]["full_mAP"], maps["proposed"]["full_mAP"]),
        "full_gallery_recall_at_1": bounds(maps["control"]["full_R"], maps["proposed"]["full_R"]),
        "identity_auroc": bounds(maps["control"]["auroc"], maps["proposed"]["auroc"]),
    }
    write_json(OUT / "core50_proposed_minus_control.json", {"unit": "physical object", "proposed_minus_control": contrast})


def square224(image: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    width, height = image.size
    scale = OUTPUT / max(width, height)
    resized = image.resize((max(1, int(round(width * scale))), max(1, int(round(height * scale)))), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (OUTPUT, OUTPUT), (255, 255, 255))
    origin = ((OUTPUT - resized.size[0]) // 2, (OUTPUT - resized.size[1]) // 2)
    canvas.paste(resized, origin)
    box = (origin[0], origin[1], origin[0] + resized.size[0], origin[1] + resized.size[1])
    return np.asarray(canvas, dtype=np.uint8), box


def mask_to_canvas(mask: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    canvas = np.zeros((OUTPUT, OUTPUT), dtype=np.uint8)
    resized = np.asarray(Image.fromarray(mask).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST), dtype=np.uint8)
    canvas[y0:y1, x0:x1] = resized
    return canvas


def patch_labels(mask: np.ndarray) -> np.ndarray:
    cells = []
    for y in range(0, OUTPUT, PATCH):
        for x in range(0, OUTPUT, PATCH):
            cells.append(float(mask[y : y + PATCH, x : x + PATCH].mean()) > 0.5)
    return np.asarray(cells, dtype=np.int8)


def labels_to_mask(labels: np.ndarray) -> np.ndarray:
    grid = labels.reshape(OUTPUT // PATCH, OUTPUT // PATCH)
    return np.repeat(np.repeat(grid, PATCH, axis=0), PATCH, axis=1)


def propagate(previous: np.ndarray, previous_labels: np.ndarray, current: np.ndarray) -> np.ndarray:
    previous = previous / np.linalg.norm(previous, axis=1, keepdims=True)
    current = current / np.linalg.norm(current, axis=1, keepdims=True)
    return previous_labels[(current @ previous.T).argmax(axis=1)]


def jaccard(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = prediction.astype(bool)
    gt = target.astype(bool)
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


def patch_tokens(model, device: torch.device, images: list[np.ndarray]) -> np.ndarray:
    rows = []
    tensor = torch.stack([torch.from_numpy(image).permute(2, 0, 1) for image in images])
    for start in range(0, len(tensor), 16):
        batch = normalize_uint8(tensor[start : start + 16], device)
        with torch.inference_mode():
            tokens = model.backbone.prepare_tokens_with_masks(batch)
            for block in model.backbone.blocks:
                tokens = block(tokens)
            tokens = model.backbone.norm(tokens)[:, 1:]
        rows.append(tokens.float().cpu().numpy())
    return np.concatenate(rows)


def score_davis(root: Path) -> None:
    if (OUT / "davis_val.json").exists():
        return
    images_root = root / "DAVIS" / "JPEGImages" / "480p"
    masks_root = root / "DAVIS" / "Annotations" / "480p"
    if not images_root.exists():
        images_root = root / "JPEGImages" / "480p"
        masks_root = root / "Annotations" / "480p"
    sequences = sorted(path.name for path in images_root.iterdir() if path.is_dir())
    if len(sequences) < 30:
        raise RuntimeError(f"expected the 30 DAVIS validation sequences, found {len(sequences)}")
    # The trainval archive contains train and val. The official val list is the
    # ImageSets file shipped in the archive. Train sequences are not scored.
    val_list = root / "DAVIS" / "ImageSets" / "2017" / "val.txt"
    if not val_list.exists():
        val_list = root / "ImageSets" / "2017" / "val.txt"
    chosen = [line.strip() for line in val_list.read_text().splitlines() if line.strip()]
    if len(chosen) != 30:
        raise RuntimeError("DAVIS val.txt does not list 30 sequences")
    progress("davis_encode", sequences=len(chosen))
    device = torch.device("cuda:0")
    models = {name: load_student("frozen" if name == "frozen_5view" else name, device) for name in METHODS}
    sequence_scores = {name: {} for name in METHODS}
    for sequence in chosen:
        frames = sorted((images_root / sequence).glob("*.jpg"))
        masks = sorted((masks_root / sequence).glob("*.png"))
        if len(frames) != len(masks) or len(frames) < 2:
            raise RuntimeError(f"{sequence} frames and masks do not align")
        canvases, boxes, originals = [], [], []
        for frame, mask_path in zip(frames, masks):
            with Image.open(frame) as image:
                canvas, box = square224(image.convert("RGB"))
            canvases.append(canvas)
            boxes.append(box)
            originals.append(np.asarray(Image.open(mask_path)))
        tokens = {}
        for name, model in models.items():
            if name == "frozen_5view":
                shifted = []
                for image in canvases:
                    for dx, dy in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
                        moved = np.full_like(image, 255)
                        source_y = slice(max(0, -dy), min(OUTPUT, OUTPUT - dy))
                        source_x = slice(max(0, -dx), min(OUTPUT, OUTPUT - dx))
                        target_y = slice(max(0, dy), min(OUTPUT, OUTPUT + dy))
                        target_x = slice(max(0, dx), min(OUTPUT, OUTPUT + dx))
                        moved[target_y, target_x] = image[source_y, source_x]
                        shifted.append(moved)
                bank = patch_tokens(model, device, shifted).reshape(len(canvases), 5, -1, 768).mean(axis=1)
                tokens[name] = bank
            else:
                tokens[name] = patch_tokens(model, device, canvases)
        object_ids = sorted(int(value) for value in np.unique(originals[0]) if int(value) != 0)
        for name in METHODS:
            object_scores = []
            for object_id in object_ids:
                binary = [(frame == object_id).astype(np.uint8) * 255 for frame in originals]
                label = patch_labels(mask_to_canvas(binary[0], boxes[0]))
                predictions = []
                for index in range(1, len(frames)):
                    label = propagate(tokens[name][index - 1], label, tokens[name][index])
                    painted = labels_to_mask(label)
                    x0, y0, x1, y1 = boxes[index]
                    crop = painted[y0:y1, x0:x1]
                    restored = np.asarray(Image.fromarray(crop.astype(np.uint8) * 255).resize((binary[index].shape[1], binary[index].shape[0]), Image.Resampling.NEAREST))
                    predictions.append(jaccard(restored > 0, binary[index] > 0))
                object_scores.append(float(np.mean(predictions)))
            sequence_scores[name][sequence] = float(np.mean(object_scores))
    reports = {name: {"jaccard": float(np.mean(list(scores.values()))), "n_sequences": len(scores)} for name, scores in sequence_scores.items()}
    contrasts = {f"{name}_minus_frozen": bounds(sequence_scores["frozen"], sequence_scores[name]) for name in METHODS if name != "frozen"}
    contrasts["proposed_minus_control"] = bounds(sequence_scores["control"], sequence_scores["proposed"])
    write_json(
        OUT / "davis_val.json",
        {
            "split": "val",
            "task": "first-frame mask propagation",
            "gate": False,
            "reports": reports,
            "contrasts_minus_frozen": {key: value for key, value in contrasts.items() if key.endswith("_minus_frozen")},
            "proposed_minus_control": contrasts["proposed_minus_control"],
            "per_sequence": sequence_scores,
        },
    )
    progress("davis_scored")


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    require_lock()
    started = time.perf_counter()
    if stage in {"all", "tie"}:
        development_tie_check()
    if stage in {"all", "abo"}:
        if not (OUT / "development_tie_check.json").exists():
            raise RuntimeError("development tie check must exist before test images")
        measure_abo()
        cache_abo()
        score_abo()
    if stage in {"all", "abo_control"}:
        contrast_proposed_control()
    if stage in {"all", "core"}:
        score_core(Path("/tmp/task3_downloads/core50_128x128.zip"))
    if stage in {"all", "core_control"}:
        contrast_core_proposed_control()
    if stage in {"all", "davis"}:
        score_davis(Path("/workspace/datasets/DAVIS2017"))
    if stage in {"all", "report"}:
        write_json(OUT / "timing.json", {"seconds": time.perf_counter() - started, "selection_unchanged": SELECTION.stat().st_size == 13999})
    progress("stage_done", name=stage)


if __name__ == "__main__":
    main()
