import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/vsr_budget_v2"
AN = ROOT / "outputs/smoothie_analysis"
OLD = AN / "toybox_epoch1"
DOC = ROOT / "docs/plans/SmoothIE_VSR_BUDGET_2026-11-30_KO.md"
DENSE = ROOT / "scripts/analysis/temporal_toybox/dense_epoch"
sys.path.insert(0, str(DENSE))
from run import forward, fresh as fresh, init_hash as init_hash
from data import DATA, FIT, DEV as DEV


def read(path):
    return json.loads(path.read_text())


def write(path, obj, replace=False):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("x") as file:
        json.dump(obj, file, allow_nan=False, indent=1)
    if replace:
        os.replace(tmp, path)
    else:
        os.link(tmp, path)
        tmp.unlink()


def append(path, obj):
    with path.open("a") as f:
        print(json.dumps(obj, allow_nan=False), file=f, flush=True)


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def torch_setup():
    torch.set_num_threads(1)


def make_schedules():
    pts = read(OUT / "timestamps.json")
    assert pts["clip_manifest_hash"] == sha(FIT)
    rows = read(FIT)["clips"]
    objects = defaultdict(list)
    offset = 0
    for row in rows:
        frames = row["frames"]
        clip = Path(frames[0]).parent.name
        centers = np.array(pts["clips"][clip]["eligible"], dtype=int)
        assert np.all((centers >= 4) & (centers < len(frames) - 4))
        objects[row["category"], row["object_id"]].extend((offset + centers).tolist())
        offset += len(frames)
    assert len(objects) == 84 and all(objects.values())
    keys = sorted(objects)
    labels = np.full(offset, -1)
    for i, k in enumerate(keys):
        labels[objects[k]] = i
    base = np.flatnonzero(labels >= 0)
    steps = (len(base) + 15) // 16
    phase = np.random.default_rng(418).permutation(len(base)) % 4
    summary = []
    for epoch in range(7):
        rng = np.random.default_rng([0, epoch, 3214])
        chunks = []
        for cat in sorted({k[0] for k in keys}):
            ks = [k for k in keys if k[0] == cat]
            for i in rng.permutation(len(ks)):
                chunks.extend(rng.permutation(objects[ks[i]]))
        groups = (
            np.pad(chunks, (0, 16 * steps - len(base)), constant_values=-1).reshape(16, steps).T
        )
        groups = groups[rng.permutation(steps)]
        groups = np.take_along_axis(groups, rng.random(groups.shape).argsort(1), axis=1)
        assert np.array_equal(np.sort(groups[groups >= 0]), base)
        assert all(len(np.unique(labels[g[g >= 0]])) == sum(g >= 0) for g in groups)
        signs = np.zeros((offset, 2), dtype="int8")
        code = (phase + epoch) % 4
        signs[base] = np.stack([2 * (code // 2) - 1, 2 * (code % 2) - 1], 1)
        path = OUT / f"schedule_{epoch}.npz"
        with path.open("xb") as file:
            np.savez(file, groups=groups, signs=signs)
        summary.append(sha(path))
    return dict(
        epochs=7,
        steps=steps,
        centers=len(base),
        clips=len(rows),
        frames=offset,
        per_object={f"{c}/{i}": len(v) for (c, i), v in sorted(objects.items())},
        schedule_hashes=summary,
        pts_sha256=sha(OUT / "timestamps.json"),
        augmentation_seed_fields=["515", "0", "epoch", "batch"],
    )


class BatchStream:
    def __init__(self, epoch):
        self.epoch = epoch
        with np.load(OUT / f"schedule_{epoch}.npz") as f:
            self.groups, self.signs = f["groups"], f["signs"]
        self.pixels = np.load(DATA / "rgb.npy", mmap_mode="r")

    def ids(self, i):
        c = self.groups[i]
        c = c[c >= 0]
        return c[:, None] + np.column_stack(
            [np.broadcast_to(np.arange(-2, 3), (len(c), 5)), 4 * self.signs[c, 0]]
        )

    def load(self, i):
        ids = self.ids(i)
        rng = np.random.default_rng([515, 0, self.epoch, i])
        b = len(ids)
        size = np.sqrt(rng.uniform(0.5, 1, b)).astype("f")
        xy = rng.uniform(-1, 1, (b, 2)).astype("f") * (1 - size[:, None])
        affine = np.zeros((b, 2, 3), "f")
        affine[:, 0, 0] = affine[:, 1, 1] = size
        affine[:, :, 2] = xy
        rgb = torch.from_numpy(self.pixels[ids.ravel()]).cuda().permute(0, 3, 1, 2).float()
        grid = F.affine_grid(
            torch.from_numpy(affine.repeat(6, axis=0)).cuda(), rgb.shape, align_corners=False
        )
        rgb = F.grid_sample(rgb, grid, padding_mode="border", align_corners=False)

        def factor():
            pairs = rng.uniform(0.9, 1.1, (b, 2)).astype("f")
            return torch.from_numpy(pairs[:, [0, 0, 0, 0, 0, 1]].reshape(-1, 1, 1, 1)).cuda()

        return (
            (((rgb - 127.5) * factor() + 127.5) * factor())
            .clamp_(0, 255)
            .round_()
            .byte()
            .permute(0, 2, 3, 1)
        )


def inputs(model, rgb):
    patch, frozen = forward(model, rgb)
    patch = F.normalize(patch, dim=-1)
    frozen = F.normalize(frozen, dim=-1)
    z = F.normalize(patch.mean(1), dim=-1).reshape(-1, 6, 768)
    ref = F.normalize(frozen.mean(1), dim=-1).reshape_as(z)
    anchor = (1 - (patch * frozen).sum(-1) - 0.2).relu().mean()
    return z, ref, anchor


def lr_for(step, steps):
    import math

    epoch = step / steps
    return 1e-5 * (
        epoch if epoch <= 1 else 0.1 + 0.9 * (1 + math.cos(math.pi * (epoch - 1) / 6)) / 2
    )
