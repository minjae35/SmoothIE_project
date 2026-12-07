"""One pilot: train the CLS cosine distance on the existing pair mixture.

The run starts from frozen DINOv2, leaves the projector unused, and stops
early when the fixed ABO subset or CORe50 development gets worse. Checkpoints
stay under outputs/smoothie_analysis/pilot and do not replace the 25-epoch run.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_smoothness_failure import subset_protocol  # noqa: E402
from eval_frozen_baseline import OUT as BASELINE_OUT, _collapse_sample  # noqa: E402
from select_smoothie import core50_protocol, encode_core50  # noqa: E402
from smoothie.engine.benchmarks import evaluate_abo, evaluate_core50  # noqa: E402
from smoothie.models.smoothie import SmoothIE, normalize_uint8  # noqa: E402
from train_smoothie import catalog, normalize, read_config  # noqa: E402
from smoothie.data.train_pairs import PairBatch, plan_epoch  # noqa: E402

PILOT = ROOT / "outputs" / "smoothie_analysis" / "pilot"
MAX_EPOCHS = 3


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def encode_subset(model: SmoothIE, protocol: dict, device: torch.device) -> dict[str, np.ndarray]:
    wanted = set()
    for group in protocol["groups"]:
        for spin in group["spins"]:
            for pair in spin["pairs"]:
                wanted.add(pair["key_a"])
                wanted.add(pair["key_b"])
            for triplet in spin["triplets"]:
                wanted.update(triplet["keys"])
    by_spin: dict[str, list[int]] = {}
    for key in wanted:
        spin_id, azimuth = key.split(":")
        by_spin.setdefault(spin_id, []).append(int(azimuth))
    features = {}
    batch = []
    keys = []

    def flush() -> None:
        if not batch:
            return
        tensor = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()
        encoded = model.embed(normalize_uint8(tensor, device)).float().cpu().numpy()
        features.update(zip(keys, encoded))
        batch.clear()
        keys.clear()

    for spin_id, azimuths in by_spin.items():
        with np.load(BASELINE_OUT / "abo_cache" / f"{spin_id}.npz") as data:
            present = {int(azimuth): np.array(image, copy=True) for image, azimuth in zip(data["fixed"], data["fixed_az"].astype(int))}
        for azimuth in azimuths:
            batch.append(present[azimuth])
            keys.append(f"{spin_id}:{azimuth}")
            if len(batch) == 128:
                flush()
    flush()
    return features


def score(model: SmoothIE, protocol: dict, metas: list[dict], device: torch.device, core: bool) -> dict:
    features = encode_subset(model, protocol, device)
    abo = evaluate_abo(protocol, features)
    collapse = _collapse_sample(features, metas)
    row = {
        "primary_mean_d": abo["primary_mean_d"],
        "primary_p95": abo["curve"]["5_small"]["p95"],
        "turning_angle": abo["turning_angle"],
        "turning_omitted": abo["turning_omitted"],
        "turning_evaluated": abo["turning_evaluated"],
        "normalized_effective_rank": collapse.get("normalized_effective_rank"),
        "effective_rank": collapse.get("effective_rank"),
        "mean_variance": collapse.get("mean_variance"),
        "n_groups": abo["n_groups"],
    }
    if core:
        identity = evaluate_core50(core50_protocol(), encode_core50(model, device))
        row["same_category_mAP"] = identity["same_category"]["mAP"]
        row["same_category_recall_at_1"] = identity["same_category"]["recall_at_1"]
    return row


def cls_cosine(model: SmoothIE, left: torch.Tensor, right: torch.Tensor, device: torch.device) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        first = model.encode_cls(normalize(left, device))
        second = model.encode_cls(normalize(right, device))
    first = F.normalize(first.float(), dim=-1)
    second = F.normalize(second.float(), dim=-1)
    return (1.0 - (first * second).sum(dim=-1)).mean()


def fails(row: dict, frozen: dict) -> list[str]:
    reasons = []
    if row["primary_mean_d"] >= frozen["primary_mean_d"]:
        reasons.append("smoothness")
    if row["normalized_effective_rank"] is None or row["normalized_effective_rank"] < 0.9 * frozen["normalized_effective_rank"]:
        reasons.append("rank")
    if row["mean_variance"] is None or row["mean_variance"] < 0.9 * frozen["mean_variance"]:
        reasons.append("variance")
    if "same_category_mAP" in row and row["same_category_mAP"] < frozen["same_category_mAP"] - 0.03:
        reasons.append("mAP")
    if "same_category_recall_at_1" in row and row["same_category_recall_at_1"] < frozen["same_category_recall_at_1"] - 0.03:
        reasons.append("recall")
    return reasons


def main() -> None:
    PILOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    config = read_config()
    protocol, spin_ids = subset_protocol()
    metas = [json.loads((BASELINE_OUT / "abo_cache" / f"{spin_id}.json").read_text()) for spin_id in spin_ids]
    published = json.loads((ROOT / "outputs" / "smoothie_train" / "selection.json").read_text())
    model = SmoothIE().to(device)
    init_state = copy.deepcopy(model.state_dict())
    for parameter in model.projector.parameters():
        parameter.requires_grad_(False)
    model.eval()
    print("scoring frozen subset", flush=True)
    frozen = score(model, protocol, metas, device, core=False)
    frozen["same_category_mAP"] = published["frozen"]["same_category_mAP"]
    frozen["same_category_recall_at_1"] = published["frozen"]["same_category_recall_at_1"]
    frozen["source"] = "subset ABO encode of the initial SmoothIE; published full CORe50 development"
    model.load_state_dict(torch.load(ROOT / "outputs" / "smoothie_train" / "epoch_0025.pt", map_location="cpu", weights_only=False)["model"])
    for parameter in model.projector.parameters():
        parameter.requires_grad_(False)
    model.eval()
    print("scoring epoch 25 subset", flush=True)
    epoch25 = score(model, protocol, metas, device, core=False)
    epoch25["same_category_mAP"] = published["rows"][-1]["same_category_mAP"]
    epoch25["same_category_recall_at_1"] = published["rows"][-1]["same_category_recall_at_1"]
    model.load_state_dict(init_state)
    for parameter in model.projector.parameters():
        parameter.requires_grad_(False)
    encoder = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(encoder, lr=float(config["encoder_lr"]), weight_decay=float(config["weight_decay"]))
    spins = catalog()["spins"]
    rows = []
    stop = None
    for epoch in range(MAX_EPOCHS):
        plan = plan_epoch(spins, epoch, int(config["seed"]), int(config["global_batch"]), float(config["near_probability"]), config["jitter"])
        loader = DataLoader(PairBatch(plan["draws"]), batch_size=int(config["global_batch"]), shuffle=False, num_workers=4, pin_memory=True)
        model.train()
        losses = []
        progress = tqdm(loader, desc=f"pilot epoch {epoch + 1}/{MAX_EPOCHS}", mininterval=0.5, dynamic_ncols=True)
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            loss = cls_cosine(model, batch["left"], batch["right"], device)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            progress.set_postfix(loss=f"{losses[-1]:.5f}", lr=f"{config['encoder_lr']:.1e}")
        torch.save(
            {"run": "pilot-cls-cosine", "epoch": epoch + 1, "model": {key: value.detach().cpu() for key, value in model.state_dict().items()}},
            PILOT / f"epoch_{epoch + 1:04d}.pt",
        )
        model.eval()
        print(f"scoring pilot epoch {epoch + 1}", flush=True)
        row = score(model, protocol, metas, device, core=True)
        row["epoch"] = epoch + 1
        row["train_cosine"] = float(np.mean(losses))
        row["reasons"] = fails(row, frozen)
        rows.append(row)
        print(json.dumps(_plain(row)), flush=True)
        if row["reasons"]:
            stop = {"epoch": epoch + 1, "reasons": row["reasons"]}
            break
    report = {
        "objective": "mean cosine distance of L2-normalized CLS on the existing 80/20 pair mixture",
        "started_from": "frozen DINOv2",
        "projector_trained": False,
        "max_epochs": MAX_EPOCHS,
        "encoder_lr": float(config["encoder_lr"]),
        "weight_decay": float(config["weight_decay"]),
        "global_batch": int(config["global_batch"]),
        "subset_spins": spin_ids,
        "frozen": frozen,
        "epoch_25": epoch25,
        "pilot": rows,
        "early_stop": stop,
        "selection_unchanged": "frozen_dinov2",
    }
    (PILOT / "pilot.json").write_text(json.dumps(_plain(report), indent=2) + "\n")
    print(json.dumps(_plain({"early_stop": stop, "pilot": rows}), indent=2), flush=True)


if __name__ == "__main__":
    main()
