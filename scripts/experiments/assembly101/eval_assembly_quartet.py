"""Compare the four saved models without repeating a finished evaluation.

ABO Control and ABO Candidate stay the existing 2000-step results. Assembly
Control and Assembly Candidate are scored only after their own checkpoints
exist, with the same geometry, preservation, and development bars.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
ABO = ROOT / "outputs" / "smoothie_analysis" / "abo_only_2000"
ASSEMBLY = ROOT / "outputs" / "smoothie_analysis" / "assembly101_train"


def existing(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main() -> None:
    abo_report = existing(ABO / "report.json")
    abo_geometry = existing(ABO / "geometry_step2000.json")
    assembly = {}
    missing = []
    for role in ("control", "candidate"):
        checkpoint = ASSEMBLY / f"{role}_step2000.pt"
        evaluation = existing(ASSEMBLY / f"{role}_eval_step2000.json")
        assembly[role] = {"checkpoint": checkpoint.exists(), "geometry": evaluation}
        if not checkpoint.exists():
            missing.append(role)
    payload = {
        "models": ["ABO Control", "ABO Candidate", "Assembly Control", "Assembly Candidate"],
        "abo_already_scored": abo_report is not None and abo_geometry is not None,
        "abo_geometry_passed": None if abo_geometry is None else abo_geometry.get("passed"),
        "assembly_missing": missing,
        "assembly_eval_started": False,
        "bars": {
            "geometry": "D5 and P95 upper <= 1.02, D5 point <= 0.95x Frozen, excess/Fixed E/jerk passes_10 versus Proposed, turning within Proposed+2 degrees, preservation bounds unchanged",
            "downstream": "CORe50 mAP +0.005 versus both control and proposed, noninferior versus proposed, multiview and HMDB +1 percentage point",
            "predictability": "chord-gain contrast and next-view identification stay separate",
        },
    }
    if missing:
        payload["reason"] = "Assembly checkpoints are not available, so the finished ABO evaluation was not repeated"
        print(json.dumps(payload, indent=2))
        return
    score_assembly()
    payload["assembly_eval_started"] = True
    payload["reason"] = "Assembly development scores were written beside the Assembly checkpoints. The ABO report was left unchanged."
    print(json.dumps(payload, indent=2))


def score_assembly() -> None:
    import os

    import torch

    from cache_anchor_motion import sha256, write_json
    from eval_instance_aware_retrieval import geometry_gate
    import eval_intermediate_downstream as downstream
    from pilot_whole_partial import SELECTION
    from train_instance_aware import README

    progress_path = ROOT / "outputs" / "smoothie_analysis" / "instance_aware" / "progress.json"
    saved = progress_path.read_bytes()
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    try:
        for role in ("control", "candidate"):
            source = ASSEMBLY / f"{role}_step2000.pt"
            alias = ASSEMBLY / f"{role}_step100.pt"
            if alias.exists():
                continue
            os.link(source, alias)
        downstream.OUT = ASSEMBLY
        candidate = json.loads((ASSEMBLY / "candidate_eval_step2000.json").read_text())
        control = json.loads((ASSEMBLY / "control_eval_step2000.json").read_text())
        gate = geometry_gate(candidate, control)
        device = torch.device("cuda:0")
        report = {
            "models": ["ABO Control", "ABO Candidate", "Assembly Control", "Assembly Candidate"],
            "abo_report": str(ABO / "report.json"),
            "geometry_gate": gate,
            "predictability": downstream.predictability(device),
            "retrieval": downstream.retrieval(device),
            "multiview": downstream.multiview(device),
            "hmdb51": downstream.hmdb(device),
        }
        if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
            raise RuntimeError("README.md or selection.json changed")
        write_json(ASSEMBLY / "quartet_report.json", report)
    finally:
        progress_path.write_bytes(saved)


if __name__ == "__main__":
    main()
