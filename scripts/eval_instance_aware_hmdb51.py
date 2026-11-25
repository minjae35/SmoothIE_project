"""Exploratory HMDB51 action readout for the frozen 100-step models.

Official split 1 train clips only. The official test labels are not scored.
Classifier settings and the fit/eval assignment are written before any accuracy.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, sha256  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from train_instance_aware import DISTILL, OUT, write_json  # noqa: E402

README = ROOT / "README.md"
VIDEO_ROOT = Path("/workspace/datasets/HMDB51/videos")
SPLIT_ROOT = Path("/workspace/datasets/HMDB51/splits/testTrainMulti_7030_splits")
LOCK_PATH = OUT / "hmdb51_lock.json"
REPORT_PATH = OUT / "hmdb51_exploratory.json"
PRACTICAL = 0.01
META_TAIL = ("np",)


def letterbox(frame_bgr: np.ndarray) -> np.ndarray:
    from PIL import Image

    rgb = Image.fromarray(frame_bgr[:, :, ::-1].copy())
    side = max(rgb.size)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(rgb, ((side - rgb.size[0]) // 2, (side - rgb.size[1]) // 2))
    return np.asarray(canvas.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)


def grab(path_text: str):
    import cv2

    capture = cv2.VideoCapture(path_text)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) < 8:
        return path_text, None, len(frames)
    chosen = [frames[int(i * len(frames) / 8)] for i in range(8)]
    return path_text, np.stack([letterbox(frame) for frame in chosen]), len(frames)


def source_of(class_name: str, filename: str) -> str | None:
    stem = filename[:-4] if filename.endswith(".avi") else filename
    marker = f"_{class_name}_"
    position = stem.rfind(marker)
    if position <= 0:
        return None
    tail = stem[position + len(marker) :]
    parts = tail.split("_")
    if len(parts) != 6 or not parts[2].startswith("np") or not parts[2][2:].isdigit() or not parts[5].isdigit():
        return None
    return stem[:position]


def load_train() -> list[dict]:
    rows = []
    for path in sorted(SPLIT_ROOT.glob("*_test_split1.txt")):
        class_name = path.name[: -len("_test_split1.txt")]
        for line in path.read_text().splitlines():
            filename, label = line.split()
            if label != "1":
                continue
            source = source_of(class_name, filename)
            if source is None:
                raise RuntimeError(f"source token missing: {class_name}/{filename}")
            rows.append({"class": class_name, "filename": filename, "source": source})
    return rows


def locate(rows: list[dict]) -> None:
    found = {}
    for path in VIDEO_ROOT.rglob("*.avi"):
        found.setdefault(path.name, []).append(path)
    missing = []
    for row in rows:
        matches = found.get(row["filename"], [])
        chosen = [path for path in matches if path.parent.name == row["class"]] or matches
        if len(chosen) > 1:
            chosen = [sorted(chosen, key=lambda path: (len(path.parts), str(path)))[0]]
        if len(chosen) != 1:
            missing.append(row["filename"])
            continue
        row["path"] = str(chosen[0])
    if missing:
        raise RuntimeError(f"{len(missing)} train clips are missing, for example {missing[:3]}")


def assign(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["class"]][row["source"]].append(row)
    generator = np.random.default_rng(0)
    fit, evaluation = [], []
    for class_name in sorted(grouped):
        sources = sorted(grouped[class_name])
        order = [sources[int(index)] for index in generator.permutation(len(sources))]
        n_eval = int(round(len(sources) / 3.0))
        n_eval = min(max(n_eval, 1), len(sources) - 1)
        chosen = set(order[:n_eval])
        for source, clips in grouped[class_name].items():
            (evaluation if source in chosen else fit).extend(clips)
    fit_keys = {(row["class"], row["source"]) for row in fit}
    eval_keys = {(row["class"], row["source"]) for row in evaluation}
    if fit_keys & eval_keys:
        raise RuntimeError("a source group is on both sides")
    return fit, evaluation


def balanced_from_flags(flags: np.ndarray, rows: list[dict]) -> float:
    buckets = defaultdict(list)
    for flag, row in zip(flags, rows):
        buckets[row["class"]].append(float(flag))
    return float(np.mean([np.mean(buckets[name]) for name in sorted(buckets)]))


def group_curves(flags: np.ndarray, rows: list[dict], draws: dict[str, np.ndarray], groups: dict[str, list[np.ndarray]]) -> np.ndarray:
    classes = sorted(groups)
    category = np.empty(draws[classes[0]].shape[0], dtype=np.float64)
    pooled = np.empty_like(category)
    for draw_index in range(len(category)):
        class_scores = []
        all_flags = []
        for class_name in classes:
            pieces = [flags[groups[class_name][int(group)]] for group in draws[class_name][draw_index]]
            joined = np.concatenate(pieces)
            class_scores.append(joined.mean())
            all_flags.append(joined)
        category[draw_index] = np.mean(class_scores)
        pooled[draw_index] = np.concatenate(all_flags).mean()
    return category, pooled


def interval(delta: np.ndarray, point: float) -> dict:
    return {
        "point": point,
        "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))],
        "lower95_one_sided": float(np.quantile(delta, 0.05)),
    }


def one_sided_p(delta: np.ndarray, point: float, margin: float) -> float:
    centered = delta - point
    count = int(np.sum(centered >= point - margin))
    return (1.0 + count) / (1.0 + len(delta))


def label_for(versus_control: dict, versus_proposed: dict) -> str:
    if versus_control["ci95"][0] > PRACTICAL and versus_proposed["ci95"][0] > PRACTICAL:
        return "사전 정의한 실질 이득의 구간은 넘음. Multiview가 이미 개선에 실패했으므로 Holm 확증은 하지 않음"
    if versus_control["ci95"][0] > 0 and versus_proposed["ci95"][0] > 0:
        return "유의하나 작음/실질 크기 불확실"
    if versus_control["point"] > PRACTICAL and versus_proposed["point"] > PRACTICAL:
        return "유망하나 불확실"
    return "추가 행동 식별 이득 없음"


def main() -> None:
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    rows = load_train()
    locate(rows)
    print(json.dumps({"train_clips": len(rows), "decoding": True}), flush=True)
    decoded = {}
    lengths = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for path_text, images, length in pool.map(grab, [row["path"] for row in rows], chunksize=8):
            decoded[path_text] = images
            lengths[path_text] = length
    kept, short = [], []
    for row in rows:
        if decoded[row["path"]] is None:
            short.append({"class": row["class"], "filename": row["filename"], "frames": lengths[row["path"]]})
            continue
        row["frames"] = decoded[row["path"]]
        kept.append(row)
    del decoded
    fit, evaluation = assign(kept)
    classes = sorted({row["class"] for row in evaluation})
    if set(classes) != set(row["class"] for row in fit):
        raise RuntimeError("fit and eval class sets differ")
    lock = {
        "exploratory": True,
        "standard_hmdb51_test": False,
        "official_test_labels_used": False,
        "split": "official split 1, train marker 1 only",
        "source_rule": "filename token before _<class>_; the following six meta fields are not part of the source. Split files contain no separate group id.",
        "group_nonoverlap": "enforced for the filename source token",
        "group_limit": "A different filename token can still be the same physical video. No independent group table exists in split 1, so the interval is a filename-token group interval.",
        "eval_fraction": "per class, seed 0 permutation of sorted source tokens; round(n/3) groups to eval, at least one and at most n-1",
        "frames": "8 indices int(i*n/8), dropped when n<8",
        "preprocess": "white letterbox to square, bicubic 224",
        "feature": "concat of the arithmetic means of the first four and last four L2 CLS vectors, time order preserved, no second normalization",
        "classifier": {
            "class": "sklearn.linear_model.LogisticRegression",
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "tol": 0.0001,
            "fit_intercept": True,
            "class_weight": None,
            "random_state": 0,
            "scaling": "none",
        },
        "primary_metric": "category-balanced top-1",
        "practical_margin": PRACTICAL,
        "bootstrap": "10000 draws, seed 0, resample filename-token groups inside each class, shared by all models",
        "train_clips_in_split": len(rows),
        "short_or_unreadable": short,
        "fit_clips": len(fit),
        "eval_clips": len(evaluation),
        "fit_groups": len({(row["class"], row["source"]) for row in fit}),
        "eval_groups": len({(row["class"], row["source"]) for row in evaluation}),
        "classes": len(classes),
        "fit": [{"class": row["class"], "source": row["source"], "filename": row["filename"]} for row in fit],
        "eval": [{"class": row["class"], "source": row["source"], "filename": row["filename"]} for row in evaluation],
    }
    write_json(LOCK_PATH, lock)
    print(json.dumps({"locked": True, "fit": len(fit), "eval": len(evaluation), "short": len(short)}), flush=True)

    import torch
    from sklearn.linear_model import LogisticRegression

    from eval_instance_aware_multiview import encode_map  # noqa: E402
    from eval_instance_aware_retrieval import load_student  # noqa: E402

    images = {}
    order = fit + evaluation
    for row_index, row in enumerate(order):
        for frame_index in range(8):
            images[(row_index, frame_index)] = row["frames"][frame_index]
        row.pop("frames")
    device = torch.device("cuda:0")
    sources = {
        "frozen": (None, False),
        "proposed": (DISTILL / "proposed.pt", False),
        "control": (OUT / "control_step100.pt", True),
        "candidate": (OUT / "candidate_step100.pt", True),
    }
    features = {}
    for name, (path, complete) in sources.items():
        if path is None:
            from train_instance_aware import FourBlockStudent
            model = FourBlockStudent().to(device).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        else:
            model = load_student(path, device, complete)
        encoded = encode_map(model, images, device)
        del model
        torch.cuda.empty_cache()
        rows_out = []
        for row_index in range(len(order)):
            bank = np.stack([encoded[(row_index, frame_index)] for frame_index in range(8)])
            rows_out.append(np.concatenate([bank[:4].mean(axis=0), bank[4:].mean(axis=0)]))
        features[name] = np.stack(rows_out)
        del encoded
        print(json.dumps({"model": name, "encoded": True}), flush=True)
    del images
    labels = np.asarray([row["class"] for row in order])
    fit_labels = labels[: len(fit)]
    eval_rows = order[len(fit) :]
    eval_labels = labels[len(fit) :]
    scores = {}
    flag_bank = {}
    for name, matrix in features.items():
        classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
        classifier.fit(matrix[: len(fit)], fit_labels)
        predicted = classifier.predict(matrix[len(fit) :])
        flags = predicted == eval_labels
        flag_bank[name] = flags.astype(np.float64)
        buckets = defaultdict(list)
        for flag, row in zip(flags, eval_rows):
            buckets[row["class"]].append(float(flag))
        scores[name] = {
            "category_balanced_top1": float(np.mean([np.mean(buckets[name]) for name in sorted(buckets)])),
            "clip_top1": float(flags.mean()),
            "iterations": int(np.max(classifier.n_iter_)),
            "per_category": {key: float(np.mean(value)) for key, value in buckets.items()},
        }
    grouped = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(eval_rows):
        grouped[row["class"]][row["source"]].append(index)
    groups = {class_name: [np.asarray(grouped[class_name][source], dtype=np.int64) for source in sorted(grouped[class_name])] for class_name in sorted(grouped)}
    generator = np.random.default_rng(0)
    draws = {class_name: generator.integers(0, len(groups[class_name]), size=(10000, len(groups[class_name]))) for class_name in groups}
    curves = {name: group_curves(flag_bank[name], eval_rows, draws, groups) for name in flag_bank}
    contrasts = {}
    p_values = {}
    for reference in ("control", "proposed", "frozen"):
        category_point = scores["candidate"]["category_balanced_top1"] - scores[reference]["category_balanced_top1"]
        clip_point = scores["candidate"]["clip_top1"] - scores[reference]["clip_top1"]
        contrasts[f"candidate_minus_{reference}"] = {
            "category_balanced_top1": interval(curves["candidate"][0] - curves[reference][0], category_point),
            "clip_top1": interval(curves["candidate"][1] - curves[reference][1], clip_point),
        }
        if reference != "frozen":
            p_values[f"candidate_minus_{reference}"] = {
                "margin_0": one_sided_p(curves["candidate"][0] - curves[reference][0], category_point, 0.0),
                "margin_0.01": one_sided_p(curves["candidate"][0] - curves[reference][0], category_point, PRACTICAL),
            }
    multiview = json.loads((OUT / "multiview_exploratory.json").read_text())["larger_comparison_p"]
    video_p = {margin: max(item[margin] for item in p_values.values()) for margin in ("margin_0", "margin_0.01")}
    report = {
        "exploratory": True,
        "standard_hmdb51_test": False,
        "official_winner": False,
        "replaces_core50": False,
        "changes_retrieval_or_multiview": False,
        "group_interval_basis": lock["group_limit"],
        "scores": scores,
        "contrasts": contrasts,
        "p_values": p_values,
        "larger_comparison_p": video_p,
        "multiview_larger_comparison_p_unchanged": multiview,
        "holm_confirmatory": False,
        "holm_reason": "Confirmatory wording needs both auxiliary tasks. The saved multiview improvement p remains 1, so the two-task Holm correction does not support a joint gain.",
        "label": label_for(contrasts["candidate_minus_control"]["category_balanced_top1"], contrasts["candidate_minus_proposed"]["category_balanced_top1"]),
        "fit_clips": len(fit),
        "eval_clips": len(evaluation),
        "eval_groups": lock["eval_groups"],
        "classes": len(classes),
    }
    write_json(REPORT_PATH, report)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("selection.json or README.md changed")
    print(json.dumps({"label": report["label"], "category": {name: scores[name]["category_balanced_top1"] for name in scores}, "clip": {name: scores[name]["clip_top1"] for name in scores}}), flush=True)


if __name__ == "__main__":
    main()
