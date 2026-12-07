"""Freeze the object-level 210/45/45 split. Does not read image pixels."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.uw_rgbd import save_json  # noqa: E402


def write_list(path: Path, names: list[str]) -> None:
    path.write_text("\n".join(names) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=ROOT / "data" / "manifests" / "index.json")
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "data" / "manifests")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-paired-categories", type=int, default=22)
    args = parser.parse_args()

    index = json.loads(args.index.read_text())
    objects = index["objects"]
    by_category: dict[str, list[str]] = defaultdict(list)
    for object_id, record in objects.items():
        by_category[record["category"]].append(object_id)
    for category in by_category:
        by_category[category].sort()

    eligible = sorted(cat for cat, ids in by_category.items() if len(ids) >= 3)
    if len(eligible) < args.n_paired_categories:
        raise SystemExit(
            f"only {len(eligible)} categories have >=3 instances; "
            f"need {args.n_paired_categories}. Not reducing the test design."
        )

    rng = random.Random(args.seed)
    paired_categories = rng.sample(eligible, args.n_paired_categories)
    test_ids: list[str] = []
    paired_members: dict[str, list[str]] = {}
    for category in paired_categories:
        chosen = rng.sample(by_category[category], 2)
        paired_members[category] = sorted(chosen)
        test_ids.extend(chosen)

    other_categories = sorted(set(by_category) - set(paired_categories))
    singleton_category = rng.choice(other_categories)
    singleton = rng.choice(by_category[singleton_category])
    test_ids.append(singleton)
    test_set = set(test_ids)
    if len(test_set) != 45:
        raise SystemExit(f"expected 45 test objects, got {len(test_set)}")

    remaining_by_category: dict[str, list[str]] = defaultdict(list)
    for object_id, record in objects.items():
        if object_id in test_set:
            continue
        remaining_by_category[record["category"]].append(object_id)

    reserved_train: list[str] = []
    val_pool: list[str] = []
    missing_train_categories = []
    for category in sorted(by_category):
        left = sorted(remaining_by_category.get(category, []))
        if not left:
            missing_train_categories.append(category)
            continue
        reserved_train.append(left[0])
        val_pool.extend(left[1:])

    if len(val_pool) < 45:
        raise SystemExit(
            f"only {len(val_pool)} objects left after reserving one train instance "
            "per category. Not changing the 45/45 held-out sizes."
        )
    val_ids = rng.sample(sorted(val_pool), 45)
    val_set = set(val_ids)
    train_set = set(reserved_train) | (set(val_pool) - val_set)

    if len(train_set) != 210 or len(val_set) != 45:
        raise SystemExit(f"split sizes train={len(train_set)} val={len(val_set)} test={len(test_set)}")
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise SystemExit("split sets overlap")

    def paths_for(ids: set[str]) -> set[str]:
        found = set()
        for object_id in ids:
            for frames in objects[object_id]["sequences"].values():
                found.update(frames)
        return found

    train_paths, val_paths, test_paths = paths_for(train_set), paths_for(val_set), paths_for(test_set)
    if train_paths & val_paths or train_paths & test_paths or val_paths & test_paths:
        raise SystemExit("image paths overlap across splits")

    categories_in_train = {objects[i]["category"] for i in train_set}
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    write_list(args.manifest_dir / "train.txt", sorted(train_set))
    write_list(args.manifest_dir / "val.txt", sorted(val_set))
    write_list(args.manifest_dir / "test.txt", sorted(test_set))

    report = {
        "seed": args.seed,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_test": len(test_set),
        "n_train_images": len(train_paths),
        "n_val_images": len(val_paths),
        "n_test_images": len(test_paths),
        "paired_categories": sorted(paired_categories),
        "paired_test_objects": paired_members,
        "n_paired_identities": sum(len(v) for v in paired_members.values()),
        "singleton_category": singleton_category,
        "singleton_object": singleton,
        "categories_in_train": len(categories_in_train),
        "categories_missing_from_train": missing_train_categories,
        "path_overlap": 0,
    }
    save_json(args.manifest_dir / "split_report.json", report)
    print(json.dumps({k: report[k] for k in [
        "seed", "n_train", "n_val", "n_test",
        "n_train_images", "n_val_images", "n_test_images",
        "n_paired_identities", "singleton_category", "singleton_object",
        "categories_in_train", "categories_missing_from_train", "path_overlap",
    ]}, indent=2))
    print(f"paired_categories {len(report['paired_categories'])}")
    print("split passed")


if __name__ == "__main__":
    main()
