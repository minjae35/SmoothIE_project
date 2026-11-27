"""Check the released seed-0 records without importing ML libraries or scoring models."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/smoothie_analysis/smooth_representation_v1"
MAIN = RUN / "main_seed0"
PILOT = RUN / "pilot_seed0_v1_1"


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_digest(path, expected):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    check(actual == expected, f"SHA-256 mismatch for {path}")


def verify(local):
    completion = read(MAIN / "completion.json")
    endpoint = read(MAIN / "endpoint.json")
    state = read(MAIN / "training_state.json")
    lock = read(MAIN / "implementation_receipt.json")
    pilot = read(PILOT / "receipt.json")
    cohort = read(MAIN / "training_cohort.json")
    decision = read(MAIN / "development_decision.json")
    verify_digest(ROOT / "configs/smooth_representation_v1.yaml", lock["config_sha"])
    verify_digest(ROOT / "docs/smooth_representation_v1.md", pilot["protocol_sha"])
    verify_digest(ROOT / "scripts/summarize_smooth_representation.py", read(MAIN / "evaluator_receipt.json")["sha256"])
    for name, sha in completion["results"].items():
        verify_digest(MAIN / name, sha)
    verify_digest(MAIN / "dev_readout_lock.json", lock["dev_lock_sha"])
    verify_digest(MAIN / "reviewed_links.json", lock["exposure_audit_sha"])
    arms = set(endpoint["per_arm"])
    check(arms == set(decision["comparisons"]) == set(pilot["arms"]) and len(arms) == 6, "arm coverage")
    with (MAIN / "development_scores.csv").open(newline="") as handle:
        scores = list(csv.DictReader(handle))
    check({s["model"] for s in scores} == set(decision["means"]), "score coverage")
    for row in scores:
        name = row["model"]
        per_unit = read(MAIN / "evaluation" / (name + ".json"))
        check(per_unit["name"] == name and per_unit["epoch"] == int(row["endpoint_epoch"]), name)
        for key, value in decision["means"][name].items():
            if key in row:
                check(float(row[key]) == value, f"{name} {key}")
    with gzip.open(ROOT / "docs/records/training_images.csv.gz", "rt", newline="") as handle:
        counts = Counter()
        memberships = defaultdict(set)
        for index, row in enumerate(csv.DictReader(handle)):
            role = row["role"]
            check(int(row["row"]) == index and role in {"fit", "monitor"}, "image assignment")
            counts[f"{role}_{row['source']}"] += 1
            for field in ("group", "family", "sha"):
                memberships[role, field].add(row[field])
    check(counts == cohort["summary"]["counts"], "image counts")
    for field in ("group", "family", "sha"):
        check(memberships["fit", field].isdisjoint(memberships["monitor", field]), field)
    epochs = completion["epochs"]
    expected = {(arm, epoch, panel) for arm in arms for epoch in range(1, epochs + 1) for panel in ("fit", "monitor")}
    with (ROOT / "docs/records/epoch_curves.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            arm, epoch, panel = row["arm"], int(row["epoch"]), row["panel"]
            expected.remove((arm, epoch, panel))
            check(float(row["M"]) == state["history"][epoch - 1][arm][panel], "curve mismatch")
    check(not expected, "missing epoch panels")
    if local:
        verify_digest(MAIN / "data/manifest.json", cohort["manifest"])
        verify_digest(PILOT / "manifest.json", cohort["prior_manifest"])
        for name, sha in completion["model_files"].items():
            verify_digest(MAIN / name, sha)
        for arm, record in pilot["arms"].items():
            verify_digest(PILOT / arm / "pilot.json", record["history_and_curves_sha"])
            verify_digest(PILOT / arm / "checkpoint.pt", record["checkpoint_sha"])
    print(f"Verified {len(arms)} arms, {len(scores)} score rows, {epochs} epochs and {sum(counts.values()):,} input rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="also verify retained manifests, selected weights and pilot histories")
    verify(parser.parse_args().local)
