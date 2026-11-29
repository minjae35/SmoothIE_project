"""Score the public MEF DINOv2-Base checkpoint on the locked SmoothIE readouts.

No training, no ALOI, no new renders. The published model is last-4-block Q/V
LoRA plus a 3x3 refinement. Both the published head and the LoRA-only head are
read at the existing 336px / 24x24 contract so they share images, coordinates,
normalization, and pooling with Frozen and the three Selective arms.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts/analysis/selective_seed0"),
    str(ROOT / "scripts/analysis/navi_external_seed0"),
    str(ROOT / "scripts/analysis/object_crop"),
]
import dev_eval as dev
import surface
from surface import Model, pooled, sample
from smoothie.models.smoothie import normalize_uint8
import evaluate as navi_eval
from freeze import NaviPairs, mk_paths, read as navi_read

HERE = ROOT / "outputs/smoothie_analysis/mef_compare"
CKPT = HERE / "dinov2_base.ckpt"
CACHE = Path("/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache")
LOCK = ROOT / "outputs/smoothie_analysis/selective_seed0/dev_lock.json"
NAVI_PROTO = ROOT / "outputs/smoothie_analysis/navi_external_seed0/protocol.json"
NAMES = ("mef_lora", "mef_published")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(__import__("json").dumps(data, indent=1, allow_nan=False))
    tmp.replace(path)


def load_mef(net):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    refine = ck["state_dict"]["refine_conv"]
    conv = torch.nn.Conv2d(768, 768, 3, padding=1)
    conv.load_state_dict(refine)
    conv.cuda().eval()
    own = dict(net.adapted.named_parameters())
    copied = {}
    for block in range(4):
        for kind, slot in (("q", 0), ("v", 1)):
            i = 2 * block + slot
            a = ck[f"w_a_{i:03d}"].detach().float()
            b = ck[f"w_b_{i:03d}"].detach().float()
            own[f"{block}.{kind}_A.weight"].data.copy_(a)
            own[f"{block}.{kind}_B.weight"].data.copy_(b)
            copied[f"block{block}.{kind}"] = [tuple(a.shape), tuple(b.shape)]
    return conv, dict(
        epoch=int(ck["epoch"]),
        global_step=int(ck["global_step"]),
        lightning=ck["pytorch-lightning_version"],
        lora_shapes=copied,
        conv_shapes={k: list(v.shape) for k, v in refine.items()},
        lora_scale="MEF adds BA with no extra scale. Our alpha/rank is 4/4=1, so the same product is used.",
    )


class Heads:
    def __init__(self):
        self.model = Model()
        self.conv, self.meta = load_mef(self.model.net)
        self.model.net.eval()

    @torch.inference_mode()
    def features(self, rgb):
        image = normalize_uint8(rgb.permute(0, 3, 1, 2), "cuda")
        bb = self.model.bb
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = bb.prepare_tokens_with_masks(image)
            for block in bb.blocks[:8]:
                x = block(x)
            for block in bb.blocks[8:]:
                x = block(x)
            tok = bb.norm(x)[:, 1:].float()
        yield "mef_lora", tok
        feat = self.conv(tok.transpose(1, 2).reshape(-1, 768, 24, 24))
        yield "mef_published", feat.flatten(2).transpose(1, 2).contiguous()


def smoke(heads):
    rgb = torch.from_numpy(np.load(CACHE / "real_rgb.npy", mmap_mode="r")[:4].copy()).cuda()
    t0 = time.perf_counter()
    outs = dict(heads.features(rgb))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    frozen = Model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        image = normalize_uint8(rgb.permute(0, 3, 1, 2), "cuda")
        y = frozen.bb.prepare_tokens_with_masks(image)
        for block in frozen.bb.blocks:
            wrapper = block.attn.qkv
            block.attn.qkv = wrapper.qkv if hasattr(wrapper, "qkv") else wrapper
            y = block(y)
        base = frozen.bb.norm(y)[:, 1:].float()
    def gap(a, b):
        return float((a - b).abs().mean())
    # Official MEF resize on one square frame: long side 640, patch grid 80, input 1120.
    del frozen
    torch.cuda.empty_cache()
    one = rgb[:1].permute(0, 3, 1, 2).float().div(255)
    t1 = time.perf_counter()
    big = F.interpolate(one, size=(1120, 1120), mode="bilinear", align_corners=False)
    from smoothie.models.smoothie import normalization_for
    stats = normalization_for("dinov2_vitb14")
    mean = torch.tensor(stats["mean"], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(stats["std"], device="cuda").view(1, 3, 1, 1)
    big = big.sub(mean).div(std)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = heads.model.bb.prepare_tokens_with_masks(big)
        for block in heads.model.bb.blocks:
            z = block(z)
        z = heads.model.bb.norm(z)[:, 1:].float()
    torch.cuda.synchronize()
    official_s = time.perf_counter() - t1
    return dict(
        batch4_336_s=elapsed,
        tokens=list(outs["mef_lora"].shape),
        mean_abs_lora_minus_frozen=gap(outs["mef_lora"], base),
        mean_abs_published_minus_lora=gap(outs["mef_published"], outs["mef_lora"]),
        official_1120_one_image_s=official_s,
        official_tokens=list(z.shape),
        decision="Scores use 336 input and the 24x24 bilinear readout. The published 1120 path is timed, not scored.",
    )


def navi(heads):
    cfg = navi_read(NAVI_PROTO)
    ds = NaviPairs()
    out = HERE / "navi"
    keys = cfg["frame_keys"]
    lookup = {k: i for i, k in enumerate(keys)}
    frames = []
    bank = {name: torch.empty((len(keys), 576, 768), device="cuda") for name in NAMES}
    start = time.time()
    for a in range(0, len(keys), 24):
        ims = []
        for key in keys[a : a + 24]:
            view = ds.view(key)
            ims.append(view.pop("rgb"))
            encoded = np.load(str(surface.WORK / "navi" / key) + ".npy")
            allowed = view["valid_patches"] & (encoded[7::14, 7::14] > 0)
            frames.append((view["K"], view["R"], view["t"], encoded, np.flatnonzero(allowed.ravel())))
        images = torch.from_numpy(np.stack(ims)).cuda()
        for name, tok in heads.features(images):
            bank[name][a : a + len(ims)] = tok
    records = {k: [] for k in NAMES}
    points = {k: [] for k in NAMES}
    worst = 0.0
    for i in cfg["panel_indices"]:
        r = ds.items[i]
        for direction, (s, t) in enumerate((("a", "b"), ("b", "a"))):
            j = 2 * i + direction
            xy = ds.xy[ds.offset[j] : ds.offset[j + 1]]
            si, ti = [lookup[mk_paths(r["scene"], r[k])["rgb"]] for k in (s, t)]
            Ks, Rs, ts, depth, _ = frames[si]
            Kt, Rt, tt, _, fg = frames[ti]
            x, y = xy[:, :2].astype(int).T
            z = 655350.0 / depth[y, x].astype("d")
            X = np.ascontiguousarray(np.c_[xy[:, :2], np.ones(len(xy))] @ np.linalg.inv(Ks).T * z[:, None])
            Rgt = Rt @ Rs.T
            target = X @ Rgt.T + (tt - Rgt @ ts)
            reproj = target @ Kt.T
            err = float(np.abs(reproj[:, :2] / reproj[:, 2:] - xy[:, 2:]).max())
            worst = max(worst, err)
            assert err < 0.01, err
            uv = torch.from_numpy(xy).cuda()
            centers = torch.from_numpy(np.c_[fg % 24, fg // 24] * 14 + 7).cuda().float()
            pixel_error = torch.cdist(uv[:, 2:].contiguous(), centers)
            correct = pixel_error <= 14
            for name in NAMES:
                tok = bank[name]
                def aligned(idx, coords):
                    return sample(tok[idx : idx + 1], torch.zeros(len(xy), dtype=torch.long, device="cuda"), coords)
                a = aligned(si, uv[:, :2])
                b = aligned(ti, uv[:, 2:])
                dist = (a - b).square().sum(1)
                sim = a @ F.normalize(tok[ti, fg], dim=1).T
                best = sim.argmax(1)
                epe = pixel_error.gather(1, best[:, None])[:, 0]
                pos = sim.masked_fill(~correct, -torch.inf).amax(1)
                neg = sim.masked_fill(correct, -torch.inf).amax(1)
                margin = (pos - neg).masked_fill(~(torch.isfinite(pos) & torch.isfinite(neg)), torch.nan)
                rr = (1 / (1 + ((sim >= pos[:, None]) & ~correct).sum(1))).masked_fill(~torch.isfinite(pos), 0)
                vals = torch.stack([dist, (epe <= 14).float(), epe, margin, rr], dim=1).cpu().numpy()
                pred = centers[best].cpu().numpy().astype("d")
                pose = navi_eval.estimate(X, pred, Kt, Rgt, j)
                info = dict(
                    index=i, id=r["id"], object=r["obj"], scene=r["scene"], direction=direction,
                    n=len(xy), gallery=len(fg), overlap=r["crop"]["overlap"],
                    identity_rotation_deg=navi_eval.angle(Rgt), pose=pose,
                    missing_margin=int(np.isnan(vals[:, 3]).sum()),
                )
                records[name].append(info)
                points[name].append(vals)
    for name in NAMES:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        navi_eval.save(folder / "directions.json", records[name])
        values = np.concatenate(points[name])
        assert values.shape[0] == cfg["counts"]["points"]
        np.savez_compressed(folder / "points.npz", values=values, offsets=np.r_[0, np.cumsum([len(a) for a in points[name]])])
    return dict(seconds=time.time() - start, max_gt_projection_error_px=worst, frames=len(keys))


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    HERE.mkdir(parents=True, exist_ok=True)
    heads = Heads()
    info = smoke(heads)
    info.update(heads.meta)
    write(HERE / "compatibility.json", info)
    print("compatibility", info, flush=True)
    dev.OUT = HERE
    dev.DATA = CACHE
    surface.OUT = HERE
    lock = navi_read(LOCK)
    t0 = time.time()
    dev.synthetic(heads, NAMES, lock)
    t1 = time.time()
    dev.real(heads, NAMES, lock)
    t2 = time.time()
    navi_info = navi(heads)
    t3 = time.time()
    write(HERE / "timing.json", dict(synthetic_s=t1 - t0, real_s=t2 - t1, navi_s=t3 - t2, navi=navi_info))
    print("done", t3 - t0, flush=True)


if __name__ == "__main__":
    main()
