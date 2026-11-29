"""Score one public Splat-and-Distill DINOv2-Base checkpoint on the locked panel.

No training, no new dataset, no ALOI. The readout is the existing 336px /
24x24 contract used for MEF, plus the existing DAVIS first-frame propagation.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "scripts/analysis/selective_seed0"),
    str(ROOT / "scripts/analysis/navi_external_seed0"),
    str(ROOT / "scripts/analysis/selective_davis"),
    str(ROOT / "scripts/analysis/object_crop"),
    str(ROOT / "src"),
]
import importlib.util
import surface
import dev_eval as dev
import compare as synthetic_compare
from smoothie.models.smoothie import normalize_uint8
import predict as davis_pred
import metrics_run


def load_mod(alias, path):
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mef = load_mod("mef_eval_mod", ROOT / "scripts/analysis/mef_compare/evaluate.py")
navi_compare = load_mod("navi_pair_compare", ROOT / "scripts/analysis/navi_external_seed0/compare.py")
from freeze import read as navi_read

HERE = ROOT / "outputs/smoothie_analysis/snd_compare"
CACHE = Path("/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache")
LOCK = ROOT / "outputs/smoothie_analysis/selective_seed0/dev_lock.json"
NAVI_PROTO = ROOT / "outputs/smoothie_analysis/navi_external_seed0/protocol.json"
DAVIS_PROTO = ROOT / "outputs/smoothie_analysis/selective_davis/protocol.json"
FILES = {
    "snd": HERE / "dinov2_base_snd.pth",
    "snd_noblend": HERE / "dinov2_base_snd_no_blending.pth",
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(__import__("json").dumps(data, indent=1, allow_nan=False))
    tmp.replace(path)


def load_backbone(path):
    bb = torch.hub.load(
        "/root/.cache/torch/hub/facebookresearch_dinov2_main",
        "dinov2_vitb14",
        source="local",
        pretrained=True,
    )
    incoming = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = bb.load_state_dict(incoming, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch missing={missing[:8]} unexpected={unexpected[:8]}")
    frozen = torch.load(
        "/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth",
        map_location="cpu",
        weights_only=False,
    )
    ref = frozen["model"] if isinstance(frozen, dict) and "model" in frozen else frozen
    means, peaks = [], []
    for key, value in incoming.items():
        if torch.is_tensor(value) and torch.is_tensor(ref.get(key)):
            delta = (value - ref[key]).abs()
            means.append(float(delta.mean()))
            peaks.append(float(delta.max()))
    gap = dict(mean_abs=float(sum(means) / len(means)), max_abs=max(peaks), changed_tensors=sum(m > 1e-6 for m in means))
    return bb.eval().cuda(), gap


class Heads:
    def __init__(self, name, path):
        self.name = name
        self.bb, self.gap = load_backbone(path)

    @torch.inference_mode()
    def features(self, rgb):
        image = normalize_uint8(rgb.permute(0, 3, 1, 2), "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.bb.prepare_tokens_with_masks(image)
            for block in self.bb.blocks:
                x = block(x)
            tok = self.bb.norm(x)[:, 1:].float()
        yield self.name, tok

    @torch.inference_mode()
    def patches(self, rgb):
        image = normalize_uint8(rgb.permute(0, 3, 1, 2), "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.bb.prepare_tokens_with_masks(image)
            for block in self.bb.blocks:
                x = block(x)
            tok = self.bb.norm(x)[:, 1:].float()
        return F.normalize(tok, dim=-1)


def identity_ap(bank, indices):
    z = np.asarray(bank[indices], dtype=np.float64)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    out = {}
    for gap, degrees in ((1, 5), (18, 90)):
        shifted = np.roll(z, -gap, axis=1)
        aps = []
        for start in range(72):
            sims = z[:, start] @ shifted[:, start].T
            positive = np.diag(sims)
            off = sims.copy()
            np.fill_diagonal(off, -2.0)
            ahead = (off >= positive[:, None] - 1e-5).sum(1)
            aps.append(float(np.mean(1.0 / (ahead + 1))))
        out[str(degrees)] = float(np.mean(aps))
    return out


def score_davis(heads):
    cfg = davis_pred.read(DAVIS_PROTO)
    start = time.time()
    jaccard, boundary = metrics_run.api()
    totals = []
    weights = []
    for name, spec in cfg["sequences"].items():
        ids = spec["frames"]
        w, h = spec["grid_wh"]
        size = tuple(spec["size"])
        from PIL import Image
        import cv2
        with Image.open(davis_pred.DATA / "Annotations/480p" / name / (ids[0] + ".png")) as im:
            first = np.asarray(im.resize((w, h), Image.Resampling.NEAREST)).copy()
        seed = F.one_hot(torch.from_numpy(first).cuda().long().flatten(), 1 + max(spec["objects"])).float()
        tiles = davis_pred.allowed_tiles(h, w)
        memory = None
        previous = __import__("collections").deque(maxlen=7)
        rows = []
        for a in range(0, len(ids), 6):
            frames = ids[a : a + 6]
            rgbs = [davis_pred.load_rgb(davis_pred.DATA / "JPEGImages/480p" / name / (i + ".jpg"), (w * 14, h * 14)) for i in frames]
            batch = heads.patches(torch.from_numpy(np.stack(rgbs)).cuda())
            for j, (idx, tok) in enumerate(zip(frames, batch, strict=True)):
                if a + j == 0:
                    memory = (tok.clone(), seed)
                    continue
                soft = davis_pred.propagate(tok, [memory, *previous], tiles)
                previous.append((tok, soft))
                pred = davis_pred.harden(soft, h, w)
                pred = np.asarray(Image.fromarray(pred).resize(size, Image.Resampling.NEAREST))
                if idx == ids[-1]:
                    continue
                with Image.open(davis_pred.DATA / "Annotations/480p" / name / (idx + ".png")) as im:
                    gt = np.array(im)
                assert pred.shape == gt.shape
                with np.errstate(divide="ignore", invalid="ignore"):
                    rows.append([[float(jaccard(gt == i, pred == i)), float(boundary(gt == i, pred == i))] for i in spec["objects"]])
        data = np.array(rows)
        assert data.shape[0] == len(ids) - 2
        assert np.isfinite(data).all()
        obj = data.mean(0)
        totals.append(np.column_stack((obj, obj.mean(1))).sum(0))
        weights.append(len(spec["objects"]))
        print("davis", name, round(time.time() - start, 1), flush=True)
    weights = np.array(weights)
    mean = np.sum(totals, axis=0) / weights.sum()
    return dict(J=float(mean[0]), F=float(mean[1]), JF=float(mean[2]), sequences=len(cfg["sequences"]), objects=int(weights.sum()), seconds=time.time() - start)


def main():
    name = sys.argv[1]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    t0 = time.time()
    heads = Heads(name, FILES[name])
    surface.OUT = HERE
    dev.OUT = HERE
    dev.DATA = CACHE
    mef.HERE = HERE
    mef.NAMES = (name,)
    synthetic_compare.OUT = HERE
    lock = navi_read(LOCK)
    t1 = time.time()
    reused = (HERE / name / "development.json").exists() and (HERE / "navi" / name / "metrics.json").exists()
    if reused:
        primary = navi_read(HERE / name / "development.json")["primary"]
        real = navi_read(HERE / name / "real_scores.json")
        navi_report = navi_read(HERE / "navi" / name / "metrics.json")
        print("reuse locked panel", name, flush=True)
    else:
        dev.synthetic(heads, (name,), lock)
        dev.real(heads, (name,), lock)
        mef.navi(heads)
        primary, _, real = synthetic_compare.summarize(name)
        navi_compare.OUT = HERE / "navi"
        navi_report, _ = navi_compare.aggregate(navi_read(NAVI_PROTO), name)
    t4 = time.time()
    bank = np.load(CACHE / f"{name}_pooled.npy", mmap_mode="r")
    ident = identity_ap(bank, lock["pose_indices"])
    video = score_davis(heads)
    t5 = time.time()
    panel = dict(
        name=name,
        file=FILES[name].name,
        weight_vs_frozen=heads.gap,
        synthetic_d5=primary["d5"],
        synthetic_pck=primary["pck"],
        synthetic_mrr=primary["mrr"],
        synthetic_margin=primary["margin"],
        category=primary["category"],
        pose_mae=primary["mae"],
        core_map=primary["map"],
        core_r1=primary["r1"],
        global_d5=real["trajectory"]["global_d5"],
        log_speed_second=real["trajectory"]["log_speed_second"],
        identity_ap5=ident["5"],
        identity_ap90=ident["90"],
        navi_aligned=navi_report["macro"]["aligned"],
        navi_pck=navi_report["macro"]["pck"],
        navi_margin=navi_report["macro"]["margin"],
        navi_rotation=navi_report["macro"]["rotation_failure_penalized"],
        davis_J=video["J"],
        davis_F=video["F"],
        davis_JF=video["JF"],
        reused_panel=reused,
        panel_s=None if reused else t4 - t1,
        davis_s=video["seconds"],
        eval_s=t5 - t0,
    )
    write(HERE / name / "panel.json", panel)
    print(panel, flush=True)


if __name__ == "__main__":
    main()
