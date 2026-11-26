"""Development evaluation for the ABO-only 2000-step pair.

The readout functions stay the existing ones. Their step100 filenames are
satisfied with hardlinks to the new step2000 checkpoints, in this directory only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, sha256, write_json  # noqa: E402
from eval_instance_aware_retrieval import geometry_gate  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from train_instance_aware import DISTILL, README  # noqa: E402
import eval_intermediate_downstream as downstream  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "abo_only_2000"
OLD = ROOT / "outputs" / "smoothie_analysis" / "instance_aware"


def link_alias(role: str) -> None:
    source = OUT / f"{role}_step2000.pt"
    alias = OUT / f"{role}_step100.pt"
    if not source.exists():
        raise RuntimeError(f"missing {source.name}")
    if alias.exists():
        return
    os.link(source, alias)


def main() -> None:
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    progress_path = OLD / "progress.json"
    saved = progress_path.read_bytes()
    try:
        for role in ("control", "candidate"):
            link_alias(role)
        downstream.OUT = OUT
        candidate = json.loads((OUT / "candidate_eval_step2000.json").read_text())
        control = json.loads((OUT / "control_eval_step2000.json").read_text())
        gate = geometry_gate(candidate, control)
        write_json(OUT / "geometry_step2000.json", gate)
        report = {
            "exploratory": True,
            "official_winner": False,
            "assembly": False,
            "steps": 2000,
            "seed": 0,
            "preservation": "H + recorded LDIFS",
            "candidate_loss": "preservation + A+B",
            "control_loss": "preservation",
            "lambda": json.loads((ROOT / "outputs/smoothie_analysis/intermediate_preservation/coefficient.json").read_text())["lambda"],
            "geometry_gate": gate,
            "preservation_metrics": {"candidate": candidate["preservation"], "control": control["preservation"]},
            "diagnostic_250": {
                role: json.loads((OUT / f"{role}_eval_step0250.json").read_text())["preservation"]
                for role in ("control", "candidate")
            },
            "downstream": None,
        }
        device = torch.device("cuda:0")
        report["predictability"] = downstream.predictability(device)
        write_json(OUT / "report.json", report)
        report["retrieval"] = downstream.retrieval(device)
        write_json(OUT / "report.json", report)
        report["multiview"] = downstream.multiview(device)
        write_json(OUT / "report.json", report)
        report["hmdb51"] = downstream.hmdb(device)
        report["downstream"] = {"retrieval": True, "multiview": True, "hmdb51": True}
        report["replaces_previous_downstream"] = False
        if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
            raise RuntimeError("README.md or selection.json changed")
        write_json(OUT / "report.json", report)
        print(json.dumps({"geometry_passed": gate["passed"], "retrieval": report["retrieval"]["means"], "multiview": report["multiview"]["category_balanced"], "hmdb51": report["hmdb51"]["category_balanced"]}, indent=2), flush=True)
    finally:
        progress_path.write_bytes(saved)


if __name__ == "__main__":
    main()
