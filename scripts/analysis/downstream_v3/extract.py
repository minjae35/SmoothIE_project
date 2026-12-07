"""Frozen-encoder feature extraction for every panel of the downstream study.

Usage: extract.py <arm> <panel>   (CUDA_VISIBLE_DEVICES selects the GPU)
Panels: toy_dev, toy_new, toy_train, toy_video24, abo
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import ABO, AN, ARMS, FEAT, ROOT, TOY_DEV, TOY_NEW, TOY_TRAIN, encode, load_model, read, write

SIZE = 336


def load_png(path):
    # Identical to the original Toybox scorer: full frame, bilinear resize to 336 x 336.
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def variants(rgb):
    """Pixel-level context controls for the retrieval audit.

    centre: the central half (by side) of the frame, upsampled to full size.
    border: the frame with the central half replaced by the per-image mean colour.
    """
    n, h, w, _ = rgb.shape
    a, b = h // 4, 3 * h // 4
    centre = torch.from_numpy(rgb[:, a:b, a:b]).permute(0, 3, 1, 2).float()
    centre = torch.nn.functional.interpolate(centre, size=(h, w), mode="bilinear", align_corners=False)
    centre = centre.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    border = rgb.copy()
    border[:, a:b, a:b] = rgb.reshape(n, -1, 3).mean(1).round().astype("u1")[:, None, None]
    return dict(centre=centre, border=border)


def run_images(model, images, batch=128, grid=0, tokens=False):
    parts = []
    for s in range(0, len(images), batch):
        parts.append(encode(model, np.ascontiguousarray(images[s : s + batch]), tokens=tokens, grid=grid))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def toy_png(model, arm, panel):
    if panel == "toy_dev":
        rows = read(TOY_DEV / "manifest.json")["rows"]
        names = sorted({Path(n).name for r in rows for k in ("rxplus", "ryplus", "series") for n in r.get(k, [])})
        folder = TOY_DEV / "png"
    else:
        folder = TOY_NEW
        names = sorted(p.name for p in folder.glob("*.png"))
    rgb = np.stack([load_png(folder / n) for n in names])
    out = run_images(model, rgb, tokens=True)
    save = dict(names=np.array(names), pooled=out["pooled"], cls=out["cls"], tokens=out["tokens"])
    for key, pix in variants(rgb).items():
        o = run_images(model, pix)
        save[f"{key}_pooled"], save[f"{key}_cls"] = o["pooled"], o["cls"]
    np.savez(FEAT / f"{panel}_{arm}.npz", **save)
    if arm == "frozen":
        np.save(FEAT / f"{panel}_rgb.npy", rgb)


def toy_train(model, arm):
    rgb = np.load(TOY_TRAIN / "rgb.npy", mmap_mode="r")
    out = run_images(model, rgb, batch=256, grid=2)
    np.savez(FEAT / f"toy_train_{arm}.npz", **out)


def toy_video24(model, arm):
    """The 24 held-out animal ryplus source clips (never used to train any encoder).

    Frames follow the training-clip rule: every fifth frame, bilinear 336 x 336, JPEG.
    """
    src = ROOT / "outputs/vsr_smoothness_origin/source_clips"
    cache = FEAT / "toy_video24_rgb.npz"
    if not cache.exists():
        clips = {}
        for mp4 in sorted(src.glob("*.mp4")):
            with tempfile.TemporaryDirectory() as td:
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-i", str(mp4), "-vf",
                     r"select=not(mod(n\,5)),scale=336:336:flags=bilinear", "-vsync", "vfr",
                     str(Path(td) / "%04d.jpg")],
                    check=True,
                )
                files = sorted(Path(td).glob("*.jpg"))
                clips[mp4.stem] = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
        np.savez(cache, **clips)
    save = {}
    with np.load(cache) as f:
        for k in f.files:
            o = run_images(model, f[k], batch=256, grid=2)
            for name, v in o.items():
                save[f"{k}|{name}"] = v
    np.savez(FEAT / f"toy_video24_{arm}.npz", **save)


class AboSet(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        # White square padding keeps the aspect ratio; the spin renders have white backgrounds.
        with Image.open(self.items[i]) as im:
            im = im.convert("RGB")
            side = max(im.size)
            canvas = Image.new("RGB", (side, side), (255, 255, 255))
            canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
            return torch.from_numpy(np.asarray(canvas.resize((SIZE, SIZE), Image.Resampling.BICUBIC)).copy())


def abo(model, arm):
    index = FEAT / "abo_index.json"
    if not index.exists():
        records = {}
        with open(ROOT / "outputs/abo_prep/spin_records.jsonl") as f:
            for line in f:
                r = __import__("json").loads(line)
                records[r["spin_id"]] = r
        spins = []
        for split in ("train", "val"):
            for d in sorted((ABO / split).glob("*/*")):
                assert len(list(d.glob("*.jpg"))) == 72
                r = records[d.name]
                assert r["split"] == split
                spins.append(dict(spin_id=d.name, split=split, product_type=r["product_type"], dir=str(d)))
        write(index, spins)
    spins = read(index)
    items = [f"{s['dir']}/{s['spin_id']}_{v:02d}.jpg" for s in spins for v in range(72)]
    loader = torch.utils.data.DataLoader(AboSet(items), batch_size=256, num_workers=40, shuffle=False)
    parts = [encode(model, b.numpy()) for b in loader]
    out = {k: np.concatenate([p[k] for p in parts]).reshape(len(spins), 72, -1) for k in parts[0]}
    np.savez(FEAT / f"abo_{arm}.npz", **out)


if __name__ == "__main__":
    arm, panel = sys.argv[1:3]
    assert arm in ARMS
    FEAT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_model(arm)
    if panel in ("toy_dev", "toy_new"):
        toy_png(model, arm, panel)
    elif panel == "toy_train":
        toy_train(model, arm)
    elif panel == "toy_video24":
        toy_video24(model, arm)
    elif panel == "abo":
        abo(model, arm)
    else:
        raise SystemExit(panel)
    print("done", arm, panel, flush=True)
