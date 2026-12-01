"""Reuse locked v2 scorers and add same-token readouts and the predeclared raw-video panel."""

from stage_train import base, fresh, torch, V, OUT, read, write, np, ARMS, N
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location(
    "locked_v2_evaluation", V.parents[1] / "scripts/analysis/vsr_budget/evaluate.py"
)
old = module_from_spec(spec)
spec.loader.exec_module(old)
import spectrum
from cache_anchor_motion import local_distances
from smoothie.metrics.trajectory import window_scores, log_speed_jerk
from smoothie.models.smoothie import normalize_uint8
import torch.nn.functional as F
import argparse, os
from collections import defaultdict


@torch.inference_mode()
def bank(m, arm, e, lock):
    p = OUT / f"{arm}_{e}_features.npy"
    ap = OUT / f"{arm}_{e}_abo_all.npy"
    if p.exists() and ap.exists():
        return np.load(p, "r"), np.load(ap, "r")
    rgb = np.load(old.CACHE / "real_rgb.npy", "r")
    valid = np.load(old.CACHE / "real_valid.npy", "r")
    idx = np.array(lock["pose_indices"])
    flat = idx.ravel()
    t = p.with_suffix(".partial.npy")
    arr = np.lib.format.open_memmap(t, "w+", dtype="f", shape=(len(rgb), 768))
    full = np.empty((len(flat), 768), "f")
    for s in range(0, len(rgb), 32):
        sl = slice(s, s + 32)
        images = normalize_uint8(
            torch.from_numpy(rgb[sl].copy()).cuda().permute(0, 3, 1, 2), "cuda"
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bb = m.backbone
            x = bb.prepare_tokens_with_masks(images)
            for block in bb.blocks:
                x = block(x)
            tokens = F.normalize(bb.norm(x)[:, 1:].float(), dim=-1)
        use = np.flatnonzero((flat >= s) & (flat < s + len(tokens)))
        if len(use):
            full[use] = F.normalize(tokens[flat[use] - s].sum(1), dim=-1).cpu().numpy()
        mask = torch.from_numpy(valid[sl].copy()).cuda().flatten(1)[:, :, None]
        arr[sl] = F.normalize((tokens * mask).sum(1), dim=-1).cpu().numpy()
    arr.flush()
    del arr
    with ap.with_suffix(".tmp").open("wb") as f:
        np.save(f, full.reshape(*idx.shape, 768))
    os.replace(ap.with_suffix(".tmp"), ap)
    os.replace(t, p)
    return np.load(p, "r"), np.load(ap, "r")


def bridge_scores(m, arm):
    result = defaultdict(dict)
    for rec in read(OUT / "evaluation_lock.json")["bridge"]:
        with np.load(OUT / "bridge_inputs" / (rec["stem"] + ".npz")) as file:
            keys = file["keys"]
            features = {}
            for fmt in ["jpeg", "raw"]:
                zz = features[fmt] = old.encode(m, file[fmt])
                key = rec["obj"]
                folder = OUT / "bridge_frozen"
                folder.mkdir(exist_ok=True)
                fp = folder / (rec["stem"] + "_" + fmt + ".npy")
                if arm == "frozen":
                    with fp.with_suffix(".tmp").open("wb") as f:
                        np.save(f, zz)
                    os.replace(fp.with_suffix(".tmp"), fp)
                basez = np.load(fp)
                c = np.array(rec["centers"])
                for h in [5, 10, 15, 20]:
                    v = zz[np.searchsorted(keys, c)]
                    y = zz[np.searchsorted(keys, c + h)]
                    result[f"toy24_{fmt}_D{h}"][key] = float(
                        (1 - (v * y).sum(1)).mean()
                    )
                for h in [5, 15]:
                    ix = np.searchsorted(keys, rec["windows"][str(h)])
                    scores = []
                    missing = 0
                    for z, ref in zip(zz[ix], basez[ix]):
                        v = window_scores(z)
                        refv = window_scores(ref)
                        j = log_speed_jerk(z)
                        if refv is None or log_speed_jerk(ref) is None:
                            continue
                        if v is None or j is None:
                            missing += 1
                            continue
                        scores.append(
                            [max(0.0, v["alpha_h"] - 0.5 * refv["alpha_coarse"]), j]
                        )
                    assert scores
                    for k, val in zip(["E", "J"], np.mean(scores, axis=0)):
                        result[f"toy24_{fmt}_{k}{h}"][key] = float(val)
                    result[f"toy24_{fmt}_missing{h}"][key] = missing
                ix = np.searchsorted(keys, c[:, None] + np.arange(4) * 5)
                edge = np.diff(zz[ix].astype("d"), axis=1)
                energy = 0.5 * (edge**2).sum((1, 2))
                net = 0.5 * (edge.sum(1) ** 2).sum(1)
                result[f"toy24_{fmt}_energy"][key] = float(energy.mean())
                result[f"toy24_{fmt}_cross"][key] = float((net - energy).mean())
            result["toy24_renderer_distance"][key] = float(
                (1 - (features["jpeg"] * features["raw"]).sum(1)).mean()
            )
    return result


def score(arm, e):
    dest = OUT / f"{arm}_{e}_metrics.json"
    if dest.exists():
        return
    torch.set_num_threads(1)
    m, _ = fresh()
    if arm == "parent":
        m, _ = base()
    elif arm in ARMS:
        ck = torch.load(
            OUT / arm / "seed_0" / f"step_{N * e:06}.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert ck["stage_step"] == N * e and ck["arm"] == arm
        m.load_lora_state(ck["model"])
    lock = read(old.LOCK)
    if arm in ["frozen", "parent"]:
        origin = V / (
            "frozen_0_metrics.json"
            if arm == "frozen"
            else "geometry_control_5_metrics.json"
        )
        data = read(origin)
        scored = data["per_unit"]
        stats = data["structure"]
        with np.load(V.parent / "vsr_smoothness_origin/abo_masks.npz") as prev:
            full = prev["features"].reshape(64, 72, 3, 2, 768)[
                :, :, 0 if arm == "frozen" else 2, 0
            ]
    else:
        z, full = bank(m, arm, e, lock)
        scored, stats = old.score_real(z, np.load(old.FROZEN, "r"), lock)
        names, features, rows = old.toy_bank(m)
        with np.load(V / "toy_frozen.npz") as f:
            assert f["names"].tolist() == names
            scored.update(old.toy_scores(names, features, rows, f["values"]))
    rows = lock["pose_rows"]
    table = {
        (r["spin_id"], j): full[i, j] for i, r in enumerate(rows) for j in range(72)
    }
    d = old.old.dev_eval
    values = local_distances(
        table, rows, d.load_pair_table({r["spin_id"] for r in rows}), d.LOW, d.HIGH
    )
    for k, f in [("all_D", "d5"), ("all_P95", "p95"), ("all_D90", "d90")]:
        scored[k] = {fam: float(v[f]) for fam, v in values.items()}
    scored.update(bridge_scores(m, arm))
    write(dest, dict(per_unit=scored, structure=stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=[*ARMS, "parent", "frozen"])
    p.add_argument("epoch", type=int)
    args = p.parse_args()
    score(args.arm, args.epoch)
    if (
        args.arm in ARMS
        and args.epoch == 5
        and not (OUT / f"{args.arm}_5_spectrum.npy").exists()
    ):
        spectrum.OUT = OUT
        spectrum.main(args.arm, 5)
