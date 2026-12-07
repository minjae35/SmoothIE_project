"""Shared paths, model loading and encoding for the GC_v3 / VSR_v3 downstream study.

Encoders are never updated here. The three arms are the Frozen DINOv2 ViT-B/14 and
the two final (additional epoch 5) LoRA checkpoints of the VSR v3 run.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs/downstream_v3"
FEAT = OUT / "features"
AN = ROOT / "outputs/smoothie_analysis"
V3 = ROOT / "outputs/vsr_v3"
ARMS = ("frozen", "gc_v3", "vsr_v3")
CHECKPOINTS = {
    "gc_v3": (
        V3 / "geometry_control/seed_0/step_029185.pt",
        "35bf942cc884e987bf1414cee60eea91aebdcf335df13e2ce0e823e9be19cbf2",
        "geometry_control",
    ),
    "vsr_v3": (
        V3 / "vsr/seed_0/step_029185.pt",
        "67515c8be5d44aaf63232c4d97501081c8fecfc244922691ac0b223d3dcb7a6f",
        "vsr",
    ),
}
TOY_TRAIN = Path("/workspace/datasets/toybox_restore")
TOY_CLIPS = AN / "temporal_toybox/clips.json"
TOY_DEV = AN / "toybox_external"
TOY_NEW = Path("/workspace/datasets/toybox_heldout/png")
ABO = Path("/workspace/datasets/ABO/eligible")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False))
    tmp.replace(path)


def load_model(arm):
    """Same construction as the VSR v3 scorer: LoRA rank 16 on the last four blocks.

    A fresh LoRA has zero-initialised B matrices, so the fresh model is the Frozen encoder.
    """
    from smoothie.models.lora_student import LoRAStudent

    torch.manual_seed(0)
    model = LoRAStudent(rank=16, alpha=16, adapted_blocks=4).eval().cuda()
    if arm != "frozen":
        path, digest, name = CHECKPOINTS[arm]
        assert sha256(path) == digest, path
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["arm"] == name and ck["stage_step"] == 29185
        model.load_lora_state(ck["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def encode(model, rgb, tokens=False, grid=0):
    """uint8 N x 336 x 336 x 3 -> dict of unit-norm readouts.

    pooled: mean of unit-norm patch tokens (the readout both arms were trained and
            scored on in the original evaluation); cls: the class token.
    """
    from smoothie.models.smoothie import normalize_uint8

    x = normalize_uint8(torch.as_tensor(rgb).cuda().permute(0, 3, 1, 2), "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        bb = model.backbone
        h = bb.prepare_tokens_with_masks(x)
        for block in bb.blocks:
            h = block(h)
        h = bb.norm(h).float()
    patch = F.normalize(h[:, 1:], dim=-1)
    out = dict(
        pooled=F.normalize(patch.sum(1), dim=-1).cpu().numpy(),
        cls=F.normalize(h[:, 0], dim=-1).cpu().numpy(),
    )
    if grid:
        side = int(patch.shape[1] ** 0.5)
        g = patch.reshape(len(patch), side, side, -1).permute(0, 3, 1, 2)
        g = F.adaptive_avg_pool2d(g, grid).flatten(2).transpose(1, 2)
        out["grid"] = F.normalize(g, dim=-1).cpu().numpy().astype("float16")
    if tokens:
        out["tokens"] = patch.cpu().numpy().astype("float16")
    return out


def toy_train_index():
    """Clip table for the 755 Toybox training clips, in rgb.npy frame order."""
    rows, offset = [], 0
    for r in read(TOY_CLIPS)["clips"]:
        stem = Path(r["frames"][0]).parent.name
        motion = stem.split("_")[-1]
        n = len(r["frames"])
        rows.append(
            dict(
                clip=stem,
                category=r["category"],
                object=r["category"] + "/" + r["object_id"],
                motion=motion,
                start=offset,
                n=n,
            )
        )
        offset += n
    assert offset == 99428 and len(rows) == 755
    return rows
