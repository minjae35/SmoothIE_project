"""Short pilot of the eval turning angle on train 5° triplets.

Preservation is not the training objective: at the frozen weights its gradient
is zero. The Laplacian is not used either, because it points the same way as
shrinking the 5° distance. Checkpoints stay under outputs/smoothie_analysis/pilot_turning.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_smoothness_failure import subset_protocol  # noqa: E402
from eval_frozen_baseline import OUT as BASELINE_OUT  # noqa: E402
from pilot_cls_smoothness import score  # noqa: E402
from smoothie.data.pairs import _crop  # noqa: E402
from smoothie.models.smoothie import SmoothIE, normalize_uint8  # noqa: E402
from train_smoothie import catalog, read_config  # noqa: E402

PILOT = ROOT / "outputs" / "smoothie_analysis" / "pilot_turning"
MAX_EPOCHS = 3
TRIPLET_BATCH = 64


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def small_triplets(spins: list[dict], epoch: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed + epoch * 100003)
    rows = []
    for spin in spins:
        edges = {(int(pair[0]), int(pair[1])) for pair in spin["near"]}
        found = [(left, right, (right + 1) % 72) for left, right in edges if (right - left) % 72 == 1 and (right, (right + 1) % 72) in edges]
        if not found:
            continue
        choice = found[int(rng.integers(0, len(found)))]
        rows.append({"spin_id": spin["spin_id"], "square": spin["square"], "azimuths": choice})
    order = rng.permutation(len(rows))
    rows = [rows[int(index)] for index in order]
    keep = (len(rows) // TRIPLET_BATCH) * TRIPLET_BATCH
    return rows[:keep]


class TripletBatch(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        row = self.rows[index]
        frames = [_crop(row["spin_id"], int(azimuth), row["square"]) for azimuth in row["azimuths"]]
        return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()


def turning_loss(features: torch.Tensor) -> torch.Tensor:
    unit = F.normalize(features, dim=-1)
    step_a = unit[:, 1] - unit[:, 0]
    step_b = unit[:, 2] - unit[:, 1]
    cosine = (step_a * step_b).sum(dim=-1) / step_a.norm(dim=-1).clamp_min(1e-6) / step_b.norm(dim=-1).clamp_min(1e-6)
    return torch.acos(cosine.clamp(-1.0 + 1e-4, 1.0 - 1e-4)).mean()


def stop_reasons(row: dict, frozen: dict) -> list[str]:
    reasons = []
    rank = row["normalized_effective_rank"]
    variance = row["mean_variance"]
    if rank is None or rank < 0.9 * frozen["normalized_effective_rank"]:
        reasons.append("rank")
    if variance is None or variance < 0.9 * frozen["mean_variance"]:
        reasons.append("variance")
    if row["same_category_mAP"] < frozen["same_category_mAP"] - 0.03:
        reasons.append("mAP")
    if row["same_category_recall_at_1"] < frozen["same_category_recall_at_1"] - 0.03:
        reasons.append("recall")
    if row["primary_mean_d"] > frozen["primary_mean_d"] * 1.10:
        reasons.append("distance_up")
    if row["turning_angle"] > frozen["turning_angle"] + 0.02:
        reasons.append("turning_up")
    return reasons


def main() -> None:
    PILOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    config = read_config()
    protocol, spin_ids = subset_protocol()
    metas = [json.loads((BASELINE_OUT / "abo_cache" / f"{spin_id}.json").read_text()) for spin_id in spin_ids]
    frozen = json.loads((ROOT / "outputs" / "smoothie_analysis" / "pilot" / "pilot.json").read_text())["frozen"]
    previous = json.loads((ROOT / "outputs" / "smoothie_analysis" / "pilot" / "pilot.json").read_text())["epoch_25"]
    model = SmoothIE().to(device)
    for parameter in model.projector.parameters():
        parameter.requires_grad_(False)
    encoder = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(encoder, lr=float(config["encoder_lr"]), weight_decay=float(config["weight_decay"]))
    spins = catalog()["spins"]
    rows = []
    stop = None
    for epoch in range(MAX_EPOCHS):
        draws = small_triplets(spins, epoch, int(config["seed"]))
        if len(draws) < TRIPLET_BATCH:
            raise RuntimeError(f"only {len(draws)} train triplets")
        loader = DataLoader(TripletBatch(draws), batch_size=TRIPLET_BATCH, shuffle=False, num_workers=4, pin_memory=True)
        model.train()
        losses = []
        progress = tqdm(loader, desc=f"turning epoch {epoch + 1}/{MAX_EPOCHS}", mininterval=0.5, dynamic_ncols=True)
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            images = batch.reshape(-1, *batch.shape[2:])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                encoded = model.encode_cls(normalize_uint8(images, device))
            loss = turning_loss(encoded.float().view(batch.shape[0], 3, -1))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            progress.set_postfix(turning=f"{losses[-1]:.4f}")
        torch.save(
            {"run": "pilot-turning", "epoch": epoch + 1, "model": {key: value.detach().cpu() for key, value in model.state_dict().items()}},
            PILOT / f"epoch_{epoch + 1:04d}.pt",
        )
        model.eval()
        print(f"scoring turning epoch {epoch + 1}", flush=True)
        row = score(model, protocol, metas, device, core=True)
        row["epoch"] = epoch + 1
        row["train_turning"] = float(np.mean(losses))
        row["n_train_triplets"] = len(draws)
        row["reasons"] = stop_reasons(row, frozen)
        rows.append(row)
        print(json.dumps(_plain(row)), flush=True)
        if row["reasons"]:
            stop = {"epoch": epoch + 1, "reasons": row["reasons"]}
            break
    report = {
        "objective": "mean angle between consecutive normalized-CLS 5° steps",
        "started_from": "frozen DINOv2",
        "train_pairs": "one small-small 5° triplet per train spin, no color jitter",
        "evaluation": "fixed 80-spin ABO validation subset and full CORe50 development",
        "frozen": frozen,
        "epoch_25": previous,
        "pilot": rows,
        "early_stop": stop,
        "selection_unchanged": "frozen_dinov2",
    }
    (PILOT / "pilot.json").write_text(json.dumps(_plain(report), indent=2) + "\n")
    print(json.dumps(_plain({"early_stop": stop, "pilot": rows}), indent=2), flush=True)


if __name__ == "__main__":
    main()
