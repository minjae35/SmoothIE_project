"""Exploratory CORe50 check of the saved 100-step checkpoints.

Geometry is read from the existing evaluation records. Retrieval runs only
when those records already meet the locked geometry and control-contrast
gates. The checkpoints are not promoted and selection.json stays untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_core50_trajectory import load_frame  # noqa: E402
from cache_anchor_motion import PROPOSED_SHA, retrieval_by_object, sha256  # noqa: E402
from eval_fourier_proposed import contrast  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol  # noqa: E402
from train_instance_aware import FourBlockStudent, OUT, encode_chunks, write_json  # noqa: E402

FROZEN_CORE = ROOT / "outputs" / "smoothie_analysis" / "core50_consecutive_cls.npz"
README = ROOT / "README.md"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
PRACTICAL_MAP = 0.005


def load_eval(role: str) -> dict:
    return json.loads((OUT / f"{role}_eval_step100.json").read_text())


def geometry_gate(candidate: dict, control: dict) -> dict:
    shared = sorted(set(candidate["families"]) & set(control["families"]))
    versus_control = {
        metric: contrast(
            {family: control["families"][family][metric] for family in shared},
            {family: candidate["families"][family][metric] for family in shared},
        )
        for metric in ("excess", "paired", "jerk")
    }
    base = candidate["base"]
    direction = base["direction"]
    checks = {
        "windows_complete": base["windows_scored"] == base["windows_locked"] == 1199,
        "d5_upper": base["d5"]["upper95_one_sided"] <= 1.02,
        "p95_upper": base["p95"]["upper95_one_sided"] <= 1.02,
        "d5_versus_frozen": candidate["d5_versus_frozen"]["passed"],
        "excess": direction["excess"]["passes_10"],
        "fixed_e": direction["paired"]["passes_10"],
        "jerk": direction["jerk"]["passes_10"],
        "turning": candidate["turning"]["passed"],
        "candidate_preservation": candidate["preservation"]["passed"],
        "control_preservation": control["preservation"]["passed"],
        "fixed_e_versus_control": versus_control["paired"]["passes_10"] and versus_control["paired"]["ci95"][1] < 0,
        "jerk_versus_control": versus_control["jerk"]["passes_10"] and versus_control["jerk"]["ci95"][1] < 0,
    }
    return {"checks": checks, "passed": all(checks.values()), "versus_control": versus_control, "control_geometry_passed": control["base"]["passed"] and control["turning"]["passed"] and control["d5_versus_frozen"]["passed"]}


def load_student(path: Path, device: torch.device, complete: bool) -> FourBlockStudent:
    model = FourBlockStudent().to(device).eval()
    state = torch.load(path, map_location="cpu", weights_only=False)
    weights = state["trainable"]
    own = dict(model.named_parameters())
    if complete:
        missing = [name for name, parameter in own.items() if parameter.requires_grad and name not in weights]
        if missing:
            raise RuntimeError(f"{path.name} is missing trainable weights")
    else:
        model.load_proposed(weights)
    with torch.no_grad():
        for name, value in weights.items():
            if name in own:
                own[name].copy_(value.to(device))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model


def encode_bank(model, images: list[np.ndarray], device: torch.device) -> np.ndarray:
    rows = []
    for start in range(0, len(images), 128):
        rows.append(encode_chunks(model, np.stack(images[start : start + 128]), device, False).float().cpu().numpy())
    return np.concatenate(rows, axis=0)


def paired(reference: dict, candidate: dict, draw: np.ndarray) -> dict:
    keys = sorted(set(reference) & set(candidate))
    left = np.array([reference[key] for key in keys])
    right = np.array([candidate[key] for key in keys])
    delta = right[draw].mean(axis=1) - left[draw].mean(axis=1)
    return {
        "units": len(keys),
        "point": float(right.mean() - left.mean()),
        "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))],
        "lower95_one_sided": float(np.quantile(delta, 0.05)),
    }


def label_map(versus_control: dict, versus_proposed: dict) -> str:
    lower_control = versus_control["ci95"][0]
    lower_proposed = versus_proposed["ci95"][0]
    point_control = versus_control["point"]
    point_proposed = versus_proposed["point"]
    if lower_control > PRACTICAL_MAP and lower_proposed > PRACTICAL_MAP:
        return "사전 정의한 실질 이득 지지"
    if lower_control > 0 and lower_proposed > 0:
        return "유의하나 작음/실질 크기 불확실"
    if point_control > PRACTICAL_MAP and point_proposed > PRACTICAL_MAP:
        return "유망하나 불확실"
    if versus_proposed["lower95_one_sided"] > -0.002 and versus_control["point"] < -0.002:
        return "기존 성능 회복"
    if versus_proposed["lower95_one_sided"] > -0.002:
        return "A+B 개선·검색 보존"
    return "추가 검색 이득 없음"


def main() -> None:
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    if sha256(DISTILL) != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    gate = geometry_gate(load_eval("candidate"), load_eval("control"))
    report = {
        "exploratory": True,
        "official_winner": False,
        "selection_updated": False,
        "new_training": False,
        "official_test_opened": False,
        "geometry_gate": gate,
    }
    if not gate["passed"]:
        report["retrieval"] = None
        report["reason"] = "geometry_or_control_contrast_failed"
        write_json(OUT / "retrieval_exploratory.json", report)
        print(json.dumps({"retrieval": False, "passed": False}), flush=True)
        return
    assert_development(development_protocol())
    device = torch.device("cuda:0")
    sequences = list_sequences()
    rows = []
    images = []
    for sequence in sequences:
        if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
            raise RuntimeError("a CORe50 sequence left development")
        for path in sequence["paths"]:
            rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            images.append(load_frame(path))
    with np.load(FROZEN_CORE, allow_pickle=True) as payload:
        stored = [str(key) for key in payload["sequence_id"]]
        wanted = [f"s{row['session']}/{row['object_id']}" for row in sequences]
        if stored != wanted:
            raise RuntimeError("the frozen CORe50 cache does not match development")
        frozen_sequences = [np.array(payload["features"][index], dtype=np.float32, copy=True) for index in range(len(sequences))]
    frozen = {}
    cursor = 0
    for sequence, bank in zip(sequences, frozen_sequences):
        if len(bank) != len(sequence["paths"]):
            raise RuntimeError("frozen CORe50 cache length does not match the frames")
        for path, vector in zip(sequence["paths"], bank):
            frozen[f"s{sequence['session']}/{sequence['object_id']}/{path.stem}"] = vector
        cursor += len(bank)
    frozen_model = FourBlockStudent().to(device).eval()
    for parameter in frozen_model.parameters():
        parameter.requires_grad_(False)
    probe = encode_bank(frozen_model, images[:1], device)[0]
    reference = frozen[rows[0]["frame"]]
    cosine = float(np.dot(probe, reference) / (np.linalg.norm(probe) * np.linalg.norm(reference)))
    if cosine < 0.999:
        raise RuntimeError(f"frozen CORe50 cache mismatch, cosine {cosine}")
    del frozen_model
    torch.cuda.empty_cache()
    banks = {"frozen": frozen}
    sources = {
        "proposed": (DISTILL, False),
        "control": (OUT / "control_step100.pt", True),
        "candidate": (OUT / "candidate_step100.pt", True),
    }
    for name, (path, complete) in sources.items():
        model = load_student(path, device, complete)
        encoded = encode_bank(model, images, device)
        banks[name] = {row["frame"]: vector for row, vector in zip(rows, encoded)}
        del model
        torch.cuda.empty_cache()
    scores = {name: retrieval_by_object(bank, rows) for name, bank in banks.items()}
    keys = sorted(scores["candidate"])
    draw = np.random.default_rng(0).integers(0, len(keys), size=(10000, len(keys)))
    contrasts = {}
    for metric in ("mAP", "recall_at_1"):
        contrasts[metric] = {
            "candidate_minus_control": paired({key: scores["control"][key][metric] for key in keys}, {key: scores["candidate"][key][metric] for key in keys}, draw),
            "candidate_minus_proposed": paired({key: scores["proposed"][key][metric] for key in keys}, {key: scores["candidate"][key][metric] for key in keys}, draw),
            "candidate_minus_frozen": paired({key: scores["frozen"][key][metric] for key in keys}, {key: scores["candidate"][key][metric] for key in keys}, draw),
        }
    means = {name: {metric: float(np.mean([row[metric] for row in table.values()])) for metric in ("mAP", "recall_at_1")} for name, table in scores.items()}
    noninferior = contrasts["mAP"]["candidate_minus_proposed"]["lower95_one_sided"] > -0.002 and contrasts["recall_at_1"]["candidate_minus_proposed"]["lower95_one_sided"] > -0.005
    frozen_screen = means["candidate"]["mAP"] >= means["frozen"]["mAP"] - 0.03 and means["candidate"]["recall_at_1"] >= means["frozen"]["recall_at_1"] - 0.03
    report.update({
        "retrieval": {
            "objects": len(keys),
            "frames": len(rows),
            "means": means,
            "contrasts": contrasts,
            "map_label": label_map(contrasts["mAP"]["candidate_minus_control"], contrasts["mAP"]["candidate_minus_proposed"]),
            "noninferior_versus_proposed": bool(noninferior),
            "frozen_screen": bool(frozen_screen),
            "frozen_cache_cosine": cosine,
        }
    })
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("README.md or selection.json changed")
    write_json(OUT / "retrieval_exploratory.json", report)
    print(json.dumps({"retrieval": True, "means": means, "label": report["retrieval"]["map_label"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
