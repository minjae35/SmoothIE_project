"""Evaluate the locked CORe50 development protocol with frozen ABO encoders."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "smoothie_analysis" / "core50_abo2000_temporal"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from analyze_core50_trajectory import load_frame
from eval_instance_aware_retrieval import load_student
from readout_data import list_sequences
from smoothie.data.core50 import assert_development, development_protocol
from train_instance_aware import encode_chunks

ABO = OUT.parent / "abo_only_2000"
ROLES = ("control", "candidate")
ORDERS = ("ordered", "shuffled_history", "shuffled_sequence")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def frame_indices(n, session, object_id):
    natural = np.arange(n)
    prior, current, target = natural[:-2], natural[1:-1], natural[2:]
    rng = np.random.default_rng([0, session, object_id, 1])
    past = prior.copy()
    past[1:] = rng.integers(0, current[1:] - 1)
    shuffled = np.random.default_rng([0, session, object_id, 2]).permutation(n)
    return {
        "ordered": (prior, current, target),
        "shuffled_history": (past, current, target),
        "shuffled_sequence": (shuffled[:-2], shuffled[1:-1], shuffled[2:]),
    }


def errors(features, indices):
    past, current, target = indices
    z = features[current]
    future = features[target]
    predicted = 2 * z - features[past]
    predicted /= np.linalg.norm(predicted, axis=1, keepdims=True)
    # Half the squared chord equals cosine distance for unit vectors.
    return {
        "copy_sum": float(0.5 * np.square(z - future).sum()),
        "extrap_sum": float(0.5 * np.square(predicted - future).sum()),
    }


def summarize(rows):
    objects = sorted({row["object"] for row in rows})
    draws = np.random.default_rng(0).integers(0, len(objects), (10000, len(objects)))

    def interval(values):
        means = values[draws].mean(axis=1)
        return {"mean": float(values.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}

    per_object = {}
    for obj in objects:
        members = [row for row in rows if row["object"] == obj]
        assert {row["session"] for row in members} == {2, 4, 6} and len(members) == 3
        per_object[obj] = {}
        for order in ORDERS:
            scores = {}
            for role in ROLES:
                entries = [r[role][order] for r in members]
                copy = sum(e["copy_sum"] for e in entries)
                if copy <= 0:
                    raise ValueError("The normalized score needs a positive pooled copy error")
                scores[role] = 1 - sum(e["extrap_sum"] for e in entries) / copy
            per_object[obj][order] = scores

    summaries = {}
    deltas = {}
    for order in ORDERS:
        vectors = {r: np.array([per_object[o][order][r] for o in objects]) for r in ROLES}
        delta = vectors["candidate"] - vectors["control"]
        deltas[order] = delta
        summaries[order] = {r: interval(v) for r, v in vectors.items()}
        summaries[order]["candidate_minus_control"] = interval(delta)
        summaries[order]["objects_candidate_above_control"] = int(np.sum(delta > 0))
    interaction = interval(deltas["ordered"] - deltas["shuffled_history"])
    return per_object, summaries, interaction


def main():
    report_path = OUT / "report.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    started = time.perf_counter()
    protocol_path = OUT / "protocol.json"
    lock = json.loads(protocol_path.read_text())
    assert_development(development_protocol())
    sequences = list_sequences()
    assert len(sequences) == 45 and sum(len(s["paths"]) for s in sequences) == 13491
    device = torch.device("cuda:0")
    models = {}
    for role in ROLES:
        path = ABO / f"{role}_step2000.pt"
        if digest(path) != lock["checkpoint_sha256"][role]:
            raise ValueError(f"Checkpoint mismatch for {role}")
        model = load_student(path, device, complete=True)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        models[role] = model

    rows = []
    with torch.inference_mode():
        for seq in sequences:
            obj = int(seq["object_id"][1:])
            frames = np.stack([load_frame(path) for path in seq["paths"]])
            indices = frame_indices(len(frames), seq["session"], obj)
            row = {"object": obj, "session": seq["session"], "frames": len(frames), "windows": len(frames) - 2}
            for role, model in models.items():
                bank = encode_chunks(model, frames, device, False).cpu().numpy().astype(np.float64)
                norm = np.linalg.norm(bank, axis=1, keepdims=True)
                if bank.shape != (len(frames), 768) or not np.allclose(norm, 1, atol=1e-5):
                    raise ValueError("Invalid unit CLS bank")
                bank /= norm
                row[role] = {order: errors(bank, idx) for order, idx in indices.items()}
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"Scored {len(rows)}/45 recordings", flush=True)
    objects, scores, interaction = summarize(rows)
    assert len(objects) == 15
    ordered = scores["ordered"]["candidate_minus_control"]
    shuffled = scores["shuffled_history"]["candidate_minus_control"]
    report = {
        "protocol_sha256": digest(protocol_path), "evaluator_sha256": digest(Path(__file__)),
        "checkpoint_sha256": lock["checkpoint_sha256"], "device": torch.cuda.get_device_name(device),
        "seconds": time.perf_counter() - started, "recordings": len(rows), "objects": len(objects),
        "frames": sum(r["frames"] for r in rows), "windows_per_order": sum(r["windows"] for r in rows),
        "scores": scores, "order_interaction": interaction,
        "relative_order_specific_gate": ordered["ci95"][0] > 0 and shuffled["mean"] <= 0,
        "candidate_beats_copy": scores["ordered"]["candidate"]["mean"] > 0,
        "independence_note": lock["independence_note"], "per_object": objects, "per_sequence": rows,
    }
    tmp = report_path.with_suffix(".pending")
    with tmp.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    # Publish a complete result without replacing an existing report.
    report_path.hardlink_to(tmp)
    tmp.unlink()
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
