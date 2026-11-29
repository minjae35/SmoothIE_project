"""CO3D multi-frame correspondence of existing Selective checkpoints.

Geometry targets are built before any model forward. Depth, cameras, foreground,
and valid-depth masks define the targets only. The matcher sees RGB features.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/analysis/selective_seed0"))
from surface import Model, normalize_uint8  # noqa: E402

DATA = Path("/workspace/datasets/CO3Dv2_single_sequence")
OUT = ROOT / "outputs/smoothie_analysis/co3d_track"
KEEP = [
    "bench", "bowl", "broccoli", "cake", "donut", "hydrant", "mouse",
    "orange", "plant", "suitcase", "toaster", "toytruck", "vase",
]
STEPS = 4
ANGLE = (8.0, 14.0)
REL = 0.05
MIN_POINTS = 32
CAP = 64
PCK = 14.0
SHORT = 336


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")


def load_ann(category: str) -> list:
    with gzip.open(DATA / category / "frame_annotations.jgz", "rt") as handle:
        return json.load(handle)


def center(row: dict) -> np.ndarray:
    rotation = np.asarray(row["viewpoint"]["R"], np.float64)
    translation = np.asarray(row["viewpoint"]["T"], np.float64)
    return -translation @ rotation.T


def angle(a: np.ndarray, b: np.ndarray) -> float:
    u, v = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))))


def load_maps(row: dict):
    with Image.open(DATA / row["depth"]["path"]) as image:
        raw = np.array(image)
    depth = np.frombuffer(raw.tobytes(), np.float16).astype(np.float32).reshape(raw.shape)
    depth = depth * float(row["depth"]["scale_adjustment"])
    with Image.open(DATA / row["depth"]["mask_path"]) as image:
        mask = np.array(image)
    if mask.ndim == 3:
        mask = mask[..., 0]
    with Image.open(DATA / row["mask"]["path"]) as image:
        foreground = np.array(image)
    if foreground.ndim == 3:
        foreground = foreground[..., 0]
    return depth, mask > 0, foreground > 0


def unproject(row, depth, ys, xs):
    height, width = depth.shape
    rotation = np.asarray(row["viewpoint"]["R"], np.float64)
    translation = np.asarray(row["viewpoint"]["T"], np.float64)
    focal = np.asarray(row["viewpoint"]["focal_length"], np.float64)
    principal = np.asarray(row["viewpoint"]["principal_point"], np.float64)
    half = min(height, width) / 2.0
    zz = depth[ys, xs].astype(np.float64)
    x_ndc = (xs + 0.5 - width / 2) / half
    y_ndc = -((ys + 0.5 - height / 2) / half)
    camera = np.stack([(x_ndc - principal[0]) * zz / focal[0], (y_ndc - principal[1]) * zz / focal[1], zz], 1)
    return (camera - translation) @ rotation.T


def project(row, points, height, width):
    rotation = np.asarray(row["viewpoint"]["R"], np.float64)
    translation = np.asarray(row["viewpoint"]["T"], np.float64)
    focal = np.asarray(row["viewpoint"]["focal_length"], np.float64)
    principal = np.asarray(row["viewpoint"]["principal_point"], np.float64)
    camera = points @ rotation + translation
    z = camera[:, 2]
    half = min(height, width) / 2.0
    x_ndc = focal[0] * camera[:, 0] / np.maximum(z, 1e-8) + principal[0]
    y_ndc = -(focal[1] * camera[:, 1] / np.maximum(z, 1e-8) + principal[1])
    return x_ndc * half + width / 2 - 0.5, y_ndc * half + height / 2 - 0.5, z


def valid_rows(frames, name):
    rows = [
        row for row in frames
        if row["sequence_name"] == name and row["mask"]["mass"] not in (None, 0, 1_000_000)
    ]
    rows.sort(key=lambda row: row["frame_number"])
    return rows


def chain_from(centers, start, steps):
    indexes = [start]
    for _ in range(steps):
        found = None
        for k in range(indexes[-1] + 1, len(centers)):
            turn = angle(centers[indexes[-1]], centers[k])
            if ANGLE[0] <= turn <= ANGLE[1]:
                found = k
                break
            if turn > ANGLE[1]:
                break
        if found is None:
            return None
        indexes.append(found)
    return indexes


def survivors(rows, indexes):
    depth, mask, foreground = load_maps(rows[indexes[0]])
    ys, xs = np.where(foreground & mask & (depth > 0))
    if len(ys) < 100:
        return None
    step = max(1, len(ys) // 2000)
    ys, xs = ys[::step], xs[::step]
    points = unproject(rows[indexes[0]], depth, ys, xs)
    alive = np.ones(len(ys), bool)
    relative = []
    targets = []
    for index in indexes[1:]:
        depth_t, mask_t, foreground_t = load_maps(rows[index])
        u, v, z = project(rows[index], points, *depth_t.shape)
        ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
        height, width = depth_t.shape
        inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height) & (z > 0)
        ok = np.zeros(len(ys), bool)
        rel = np.full(len(ys), np.nan)
        ii = np.where(inside)[0]
        if len(ii) == 0:
            return None
        got = depth_t[vi[ii], ui[ii]].astype(np.float64)
        rel[ii] = np.abs(z[ii] - got) / np.maximum(got, 1e-6)
        ok[ii] = (rel[ii] < REL) & mask_t[vi[ii], ui[ii]] & foreground_t[vi[ii], ui[ii]] & (got > 0)
        alive &= ok
        relative.append(float(np.median(rel[ii])))
        targets.append(np.stack([u, v], 1))
    return alive, np.stack([xs, ys], 1), np.stack(targets), relative


def build():
    split = json.loads((DATA / "smoothie_sequence_split.json").read_text())
    hold = [row for row in split["sequences"] if row["split"] == "internal_holdout"]
    empty = []
    chosen = []
    rejected = []
    for category in KEEP:
        record = next(row for row in hold if row["category"] == category)
        sample = next((DATA / category / record["sequence_name"] / "depths").glob("*.png"))
        if int(np.array(Image.open(sample)).max()) == 0:
            empty.append(category)
            continue
        frames = load_ann(category)
        rows = valid_rows(frames, record["sequence_name"])
        centers = np.stack([center(row) for row in rows])
        hit = None
        for start in range(0, len(rows) - 8, 20):
            indexes = chain_from(centers, start, STEPS)
            if indexes is None:
                continue
            packed = survivors(rows, indexes)
            if packed is None:
                continue
            alive, query, targets, relative = packed
            if int(alive.sum()) >= MIN_POINTS:
                hit = (indexes, alive, query, targets, relative, rows)
                break
        if hit is None:
            rejected.append(category)
            continue
        indexes, alive, query, targets, relative, rows = hit
        keep = np.flatnonzero(alive)[:CAP]
        frames_out = []
        for index in indexes:
            row = rows[index]
            frames_out.append({
                "frame_number": int(row["frame_number"]),
                "image": row["image"]["path"],
                "size": [int(row["image"]["size"][0]), int(row["image"]["size"][1])],
            })
        span = angle(centers[indexes[0]], centers[indexes[-1]])
        chosen.append({
            "category": category,
            "sequence_name": record["sequence_name"],
            "indexes": indexes,
            "frames": frames_out,
            "query_xy": query[keep].astype(np.float32),
            "target_uv": targets[:, keep].astype(np.float32),
            "verified_before_cap": int(alive.sum()),
            "n_points": int(len(keep)),
            "step_relative_median_all": relative,
            "span_deg": span,
        })
    return {
        "holdout_sequences": len(hold),
        "holdout_with_depth": len(KEEP) - len(empty),
        "empty_depth": empty,
        "rejected": rejected,
        "sequences": chosen,
    }


def grid_wh(height, width):
    if height <= width:
        nh = SHORT
        nw = max(SHORT, int(round(width * SHORT / height / 14.0)) * 14)
    else:
        nw = SHORT
        nh = max(SHORT, int(round(height * SHORT / width / 14.0)) * 14)
    return nw, nh


def resize_rgb(path, size):
    image = cv2.imread(str(DATA / path))
    if image is None:
        raise OSError(path)
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_resized(xy, src_hw, dst_wh):
    height, width = src_hw
    dst_w, dst_h = dst_wh
    x = (xy[..., 0] + 0.5) * dst_w / width - 0.5
    y = (xy[..., 1] + 0.5) * dst_h / height - 0.5
    return np.stack([x, y], -1)


def sample_at(tokens, xy, width):
    # tokens: (N, C) on a patch grid. xy are resized-image pixels.
    grid_w = width // 14
    grid_h = tokens.shape[0] // grid_w
    feat = tokens.view(grid_h, grid_w, -1).permute(2, 0, 1)[None]
    norm_x = (xy[:, 0] + 0.5) / width * 2 - 1
    norm_y = (xy[:, 1] + 0.5) / (grid_h * 14) * 2 - 1
    grid = torch.stack([norm_x, norm_y], -1).view(1, -1, 1, 2)
    sampled = F.grid_sample(feat, grid, align_corners=False, mode="bilinear")
    return F.normalize(sampled[0, :, :, 0].T, dim=-1)


def match(query, gallery):
    return torch.argmax(query @ gallery.T, dim=1)


def patch_center(index, grid_w):
    row, col = torch.div(index, grid_w, rounding_mode="floor"), index % grid_w
    return torch.stack([(col.float() + 0.5) * 14, (row.float() + 0.5) * 14], -1)


def checkpoint(arm, seed):
    if seed == 0:
        return ROOT / "outputs/smoothie_analysis/selective_seed0" / arm / "checkpoint.pt"
    return ROOT / "outputs/smoothie_analysis/selective_replication" / f"seed{seed}" / arm / "checkpoint.pt"


def load_tails():
    base = Model()
    tails = {"frozen": [block for block in base.bb.blocks[8:]]}
    # Deepcopy after the frozen snapshot. Later loads must not alias it.
    import copy
    tails["frozen"] = copy.deepcopy(base.bb.blocks[8:])
    order = []
    for seed in (0, 1, 2):
        for arm in ("control", "local"):
            ckpt = torch.load(checkpoint(arm, seed), map_location="cpu", weights_only=False)
            if (ckpt["arm"], int(ckpt["seed"]), int(ckpt["step"])) != (arm, seed, 10000):
                raise RuntimeError(f"unexpected checkpoint {arm} {seed}")
            for scale in (1.0, 0.5):
                state = {key: value.clone() for key, value in ckpt["model"].items()}
                if scale == 0.5:
                    for key in state:
                        if key.endswith("q_B.weight") or key.endswith("v_B.weight"):
                            state[key].mul_(0.5)
                base.net.load_lora_state(state)
                key = f"{arm}_s{seed}_x{scale}"
                tails[key] = copy.deepcopy(base.bb.blocks[8:])
                order.append(key)
    return base.bb, tails, ["frozen", *order]


@torch.inference_mode()
def encode(backbone, tails, names, rgbs):
    batch = torch.from_numpy(np.stack(rgbs)).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = backbone.prepare_tokens_with_masks(normalize_uint8(batch.permute(0, 3, 1, 2), "cuda"))
        for block in backbone.blocks[:8]:
            tokens = block(tokens)
    out = {}
    for name in names:
        hidden = tokens
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block in tails[name]:
                hidden = block(hidden)
            patch = backbone.norm(hidden)[:, 1:].float()
        out[name] = F.normalize(patch, dim=-1)
    return out


def bootstrap(values, rng):
    values = np.asarray(values, np.float64)
    draws = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def score(geometry):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    backbone, tails, names = load_tails()
    per_model = {name: [] for name in names}
    started = time.time()
    prepared = []
    for seq in geometry["sequences"]:
        frames = []
        for frame in seq["frames"]:
            height, width = frame["size"]
            dst = grid_wh(height, width)
            rgb = resize_rgb(frame["image"], dst)
            frames.append({"rgb": rgb, "dst": dst, "src": (height, width), "path": frame["image"]})
        query_r = to_resized(seq["query_xy"], frames[0]["src"], frames[0]["dst"])
        targets = [
            to_resized(seq["target_uv"][t], frames[t + 1]["src"], frames[t + 1]["dst"])
            for t in range(STEPS)
        ]
        prepared.append({"seq": seq, "frames": frames, "query": query_r, "targets": targets})
    # One other-sequence query frame per sequence, already in the set: use the next sequence.
    features = []
    for item in prepared:
        rgbs = [frame["rgb"] for frame in item["frames"]]
        features.append(encode(backbone, tails, names, rgbs))
    rng = np.random.default_rng(0)
    summary = {}
    for name in names:
        rows = []
        for i, item in enumerate(prepared):
            toks = features[i][name]
            grid_w = item["frames"][0]["dst"][0] // 14
            query = sample_at(toks[0], torch.tensor(item["query"], device="cuda"), item["frames"][0]["dst"][0])
            long_err = []
            cont_err = []
            feat = query
            for t in range(STEPS):
                gallery = toks[t + 1]
                gw = item["frames"][t + 1]["dst"][0] // 14
                pred = match(query, gallery)
                center = patch_center(pred, gw)
                gt = torch.tensor(item["targets"][t], device="cuda")
                long_err.append(torch.linalg.norm(center - gt, dim=1).cpu().numpy())
                pred_c = match(feat, gallery)
                center_c = patch_center(pred_c, gw)
                cont_err.append(torch.linalg.norm(center_c - gt, dim=1).cpu().numpy())
                feat = gallery[pred_c]
            long_err = np.stack(long_err)
            cont_err = np.stack(cont_err)
            if not np.allclose(long_err[0], cont_err[0]):
                raise RuntimeError("first step of the two modes diverged")
            # Discrimination uses the true last-frame location only as a score.
            last = sample_at(toks[-1], torch.tensor(item["targets"][-1], device="cuda"), item["frames"][-1]["dst"][0])
            other = features[(i + 1) % len(prepared)][name][0]
            positive = (query * last).sum(-1)
            negative = (query @ other.T).amax(1)
            margin = (positive - negative).mean().item()
            rows.append({
                "category": item["seq"]["category"],
                "long_final_median": float(np.median(long_err[-1])),
                "cont_final_median": float(np.median(cont_err[-1])),
                "long_pck": float((long_err[-1] <= PCK).mean()),
                "cont_pck": float((cont_err[-1] <= PCK).mean()),
                "long_step_median": [float(np.median(long_err[t])) for t in range(STEPS)],
                "cont_step_median": [float(np.median(cont_err[t])) for t in range(STEPS)],
                "margin": float(margin),
            })
        per_model[name] = rows
    # Seed-average the 0.5 and 1.0 arms, then sequence bootstrap.
    def series(arm, scale, key):
        acc = None
        for seed in (0, 1, 2):
            values = np.array([row[key] for row in per_model[f"{arm}_s{seed}_x{scale}"]], np.float64)
            acc = values if acc is None else acc + values
        return acc / 3.0

    contrasts = {}
    for scale in (0.5, 1.0):
        for mode, key in (("long", "long_final_median"), ("cont", "cont_final_median"), ("long_pck", "long_pck"), ("cont_pck", "cont_pck"), ("margin", "margin")):
            local = series("local", scale, key)
            control = series("control", scale, key)
            # Error: control - local > 0 means local is better. PCK and margin: local - control > 0.
            if "median" in key:
                delta = control - local
            else:
                delta = local - control
            mean, lo, hi = bootstrap(delta, rng)
            contrasts[f"x{scale}_{mode}"] = {
                "local": [float(v) for v in local],
                "control": [float(v) for v in control],
                "delta_mean": mean,
                "ci95": [lo, hi],
                "local_mean": float(local.mean()),
                "control_mean": float(control.mean()),
            }
    frozen_rows = per_model["frozen"]
    frozen = {
        key: float(np.mean([row[key] for row in frozen_rows]))
        for key in ("long_final_median", "cont_final_median", "long_pck", "cont_pck", "margin")
    }
    primary = contrasts["x0.5_long"]["ci95"][0] > 0 and contrasts["x0.5_cont"]["ci95"][0] > 0
    partial = (contrasts["x0.5_long"]["ci95"][0] > 0) ^ (contrasts["x0.5_cont"]["ci95"][0] > 0)
    verdict = "smoothness_adds_multiframe" if primary else ("partial_one_mode" if partial else "no_added_multiframe_utility")
    payload = {
        "verdict": verdict,
        "primary_requires": "both long-term and continuous final-error CIs of 0.5 local versus 0.5 control entirely favor local",
        "frozen": frozen,
        "contrasts": contrasts,
        "models": per_model,
        "seconds": time.time() - started,
        "pck_px": PCK,
    }
    write_json(OUT / "results.json", payload)
    print(verdict, "seconds", round(payload["seconds"], 1), flush=True)
    for key in ("x0.5_long", "x0.5_cont", "x0.5_margin", "x1.0_long", "x1.0_cont"):
        row = contrasts[key]
        print(key, "L", round(row["local_mean"], 4), "C", round(row["control_mean"], 4), "d", round(row["delta_mean"], 4), "ci", [round(v, 4) for v in row["ci95"]], flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    geometry = build()
    serial = []
    arrays = {}
    for seq in geometry["sequences"]:
        arrays[f"{seq['category']}_query"] = seq["query_xy"]
        arrays[f"{seq['category']}_target"] = seq["target_uv"]
        serial.append({key: value for key, value in seq.items() if key not in ("query_xy", "target_uv")})
    np.savez_compressed(OUT / "targets.npz", **arrays)
    protocol = {
        "exposure": "internal_holdout of the earlier CO3D LoRA pilot. Not a sealed final test. Selective weights were not trained on these sequences.",
        "holdout_sequences": geometry["holdout_sequences"],
        "holdout_with_depth": geometry["holdout_with_depth"],
        "empty_depth": geometry["empty_depth"],
        "rejected_by_visibility": geometry["rejected"],
        "included": [row["category"] for row in serial],
        "chain": "earliest start on a stride of 20; four steps; each step is the first later frame whose camera angle is in [8, 14] degrees",
        "point_rule": "foreground and valid depth, stride about 2000, relative depth error under 0.05 on every target, foreground at the landing pixel, then the first 64 in raster order",
        "minimum_sequences": 8,
        "matcher": "nearest patch by cosine over all target patches. No depth, mask, camera, or ground-truth coordinate is an input.",
        "long_term": "query feature is bilinear at the first-frame point and is reused at every later frame",
        "continuous": "after the first prediction, the query feature is the feature of the predicted patch",
        "primary": "sequence-paired bootstrap of seed-averaged final-frame median error. 0.5 local must beat 0.5 control on both modes, CI entirely positive for control-minus-local.",
        "stop": "if the primary fails, do not retune the angle, the depth tolerance, the point cap, or the sequence list, and do not train",
        "sequences": serial,
    }
    if len(protocol["included"]) < protocol["minimum_sequences"]:
        protocol["stopped"] = "fewer than 8 sequences have a verified chain"
        write_json(OUT / "protocol.json", protocol)
        raise SystemExit(protocol["stopped"])
    write_json(OUT / "protocol.json", protocol)
    print("included", protocol["included"], flush=True)
    for row in serial:
        print(row["category"], "n", row["n_points"], "verified", row["verified_before_cap"], "span", round(row["span_deg"], 1), "rel", [round(v, 3) for v in row["step_relative_median_all"]], flush=True)
    if "--geometry-only" in sys.argv:
        return
    # Attach arrays back for scoring.
    for seq, row in zip(geometry["sequences"], serial):
        pass
    score(geometry)


if __name__ == "__main__":
    main()
