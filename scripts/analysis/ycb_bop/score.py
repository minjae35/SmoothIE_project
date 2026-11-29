"""Score the locked YCB-BOP pairs. The protocol file is not edited."""

from __future__ import annotations

import copy
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path("/workspace/SmoothIE_project")
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts/analysis/selective_seed0"),
    str(ROOT / "scripts/analysis/mef_compare"),
    str(ROOT / "scripts/analysis/ycb_bop"),
]
from census import ANN, N, P, ZIP, angle, camera_center, load_gray  # noqa: E402
from evaluate import Heads  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from surface import Model, sample  # noqa: E402

OUT = ROOT / "outputs/smoothie_analysis/ycb_bop_confirm"
HALF = ROOT / "outputs/smoothie_analysis/selective_half"
PROTOCOL = OUT / "protocol.json"


def sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_pair(zf, scene, image_id, pose, camera, info):
    if info["visib_fract"] < 0.5:
        return None
    stem = f"test/{scene:06d}"
    gt = json.loads((ANN / f"{scene:06d}" / "scene_gt.json").read_text())
    instance = next(i for i, row in enumerate(gt[str(image_id)]) if int(row["obj_id"]) == int(pose["obj_id"]))
    mask = load_gray(zf, f"{stem}/mask_visib/{image_id:06d}_{instance:06d}.png") > 0
    depth = load_gray(zf, f"{stem}/depth/{image_id:06d}.png").astype(np.float64) * float(camera["depth_scale"])
    rgb = cv2.cvtColor(load_gray(zf, f"{stem}/rgb/{image_id:06d}.png"), cv2.COLOR_BGR2RGB)
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    side = int(np.ceil(1.25 * max(x1 - x0, y1 - y0)))
    left = (x0 + x1 - side) // 2
    top = (y0 + y1 - side) // 2
    scale = N / side
    intr = np.asarray(camera["cam_K"], dtype=np.float64).reshape(3, 3)
    camera_vec = np.array([intr[0, 0] * scale, intr[1, 1] * scale, (intr[0, 2] - left) * scale, (intr[1, 2] - top) * scale])
    cropped_depth = np.zeros((N, N), dtype=np.float64)
    cropped_mask = np.zeros((N, N), dtype=bool)
    src_y = top + (np.arange(N) + 0.5) / scale
    src_x = left + (np.arange(N) + 0.5) / scale
    iy = np.floor(src_y).astype(np.int32)
    ix = np.floor(src_x).astype(np.int32)
    valid_y = (iy >= 0) & (iy < mask.shape[0])
    valid_x = (ix >= 0) & (ix < mask.shape[1])
    yy, xx = np.meshgrid(np.where(valid_y, iy, 0), np.where(valid_x, ix, 0), indexing="ij")
    inside = valid_y[:, None] & valid_x[None, :]
    cropped_depth[inside] = depth[yy[inside], xx[inside]]
    cropped_mask[inside] = mask[yy[inside], xx[inside]] & (cropped_depth[inside] > 0)
    kernel = np.ones((3, 3), np.uint8)
    jump = cv2.dilate(cropped_depth, kernel) - cv2.erode(cropped_depth, kernel) > 0.03 * cropped_depth
    safe = cv2.distanceTransform((cropped_mask & ~jump).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > 14
    rotation = np.asarray(pose["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
    translation = np.asarray(pose["cam_t_m2c"], dtype=np.float64)
    canvas = Image.new("RGB", (side, side), (127, 127, 127))
    region = (max(0, left), max(0, top), min(rgb.shape[1], left + side), min(rgb.shape[0], top + side))
    crop = rgb[region[1]:region[3], region[0]:region[2]]
    canvas.paste(Image.fromarray(crop), (region[0] - left, region[1] - top))
    resized = np.asarray(canvas.resize((N, N), Image.Resampling.BICUBIC), dtype=np.uint8)
    return resized, (cropped_depth, cropped_mask, safe, camera_vec, rotation, translation)


def matched(source, target):
    depth, mask, safe, intr, rotation, translation = source
    depth2, mask2, safe2, intr2, rotation2, translation2 = target
    yy, xx = np.mgrid[2:N:4, 2:N:4]
    pick = mask[yy, xx]
    x = xx[pick]
    y = yy[pick]
    uv = np.column_stack((x + 0.5, y + 0.5)).astype(np.float64)

    def unproject(points, values, camera):
        return np.column_stack(((points - camera[2:]) / camera[:2], np.ones(len(values)))) * values[:, None]

    def project(points, camera):
        return points[:, :2] / np.maximum(points[:, 2:], 1e-8) * camera[:2] + camera[2:]

    points = unproject(uv, depth[y, x], intr)
    mapped = ((points - translation) @ rotation) @ rotation2.T + translation2
    projected = project(mapped, intr2)
    valid = (mapped[:, 2] > 0) & (projected >= 0).all(1) & (projected < N).all(1)
    ix, iy = np.floor(projected).astype(np.int64).clip(0, N - 1).T
    observed = depth2[iy, ix]
    valid &= mask2[iy, ix] & (np.abs(mapped[:, 2] - observed) <= 0.01 * np.maximum(observed, 1e-8))
    back = unproject(np.column_stack((ix + 0.5, iy + 0.5)), observed, intr2)
    back = ((back - translation2) @ rotation2) @ rotation.T + translation
    valid &= (back[:, 2] > 0) & (np.linalg.norm(project(back, intr) - uv, axis=1) <= 1.5)
    valid &= safe[y, x] & safe2[iy, ix]
    source_ids = (y // P) * (N // P) + x // P
    target_ids = (iy // P) * (N // P) + ix // P
    chosen = np.flatnonzero(valid)
    graph = csr_matrix((np.ones(len(chosen), np.int32), (source_ids[chosen], target_ids[chosen])), shape=((N // P) ** 2, (N // P) ** 2))
    assignment = maximum_bipartite_matching(graph, perm_type="column")
    source_uv = []
    target_uv = []
    used = set()
    for sample_index in chosen:
        pair = (int(source_ids[sample_index]), int(target_ids[sample_index]))
        if assignment[pair[0]] != pair[1] or pair in used:
            continue
        used.add(pair)
        source_uv.append(uv[sample_index])
        target_uv.append(projected[sample_index])
    return np.asarray(source_uv, dtype=np.float32), np.asarray(target_uv, dtype=np.float32)


def foreground(view) -> np.ndarray:
    _depth, mask, _safe, *_rest = view
    centers = []
    for row in range(24):
        for col in range(24):
            if mask[row * 14 + 7, col * 14 + 7]:
                centers.append(row * 24 + col)
    return np.asarray(centers, dtype=np.int64)


def pair_metrics(features, source_index, target_index, source_uv, target_uv, gallery):
    source = sample(features[source_index:source_index + 1], torch.zeros(len(source_uv), dtype=torch.long, device="cuda"), torch.from_numpy(source_uv).cuda())
    target = sample(features[target_index:target_index + 1], torch.zeros(len(target_uv), dtype=torch.long, device="cuda"), torch.from_numpy(target_uv).cuda())
    same = (source - target).square().sum(1)
    similarity = source @ torch.nn.functional.normalize(features[target_index, gallery], dim=-1).T
    centers = torch.stack((gallery % 24, torch.div(gallery, 24, rounding_mode="floor")), dim=1).float() * 14 + 7
    error = torch.cdist(torch.from_numpy(target_uv).cuda(), centers)
    hit = error.gather(1, similarity.argmax(1)[:, None])[:, 0] <= 14
    other = (source @ target.T).square()  # placeholder overwritten below
    cosine = source @ target.T
    different = (2 - 2 * cosine).masked_fill(torch.eye(len(source), device="cuda", dtype=torch.bool), torch.nan)
    return {
        "same": float(same.mean()),
        "pck": float(hit.float().mean()),
        "different": float(torch.nanmean(different)),
        "n": int(len(source_uv)),
    }


class Tails:
    def __init__(self, names):
        self.model = Model()
        self.layers = {}
        if "frozen" in names:
            self.layers["frozen"] = copy.deepcopy(self.model.bb.blocks[8:])
        for name in names:
            if name == "frozen":
                continue
            arm, seed = name.split("_")
            checkpoint = torch.load(HALF / f"{arm}_{seed}" / "checkpoint.pt", map_location="cpu", weights_only=False)
            assert checkpoint["arm"] == arm and checkpoint["seed"] == int(seed) and checkpoint["scale"] == 0.5 and checkpoint["step"] == 10000
            self.model.net.load_lora_state(checkpoint["model"])
            self.layers[name] = copy.deepcopy(self.model.bb.blocks[8:])

    @torch.inference_mode()
    def features(self, rgb):
        backbone = self.model.bb
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = backbone.prepare_tokens_with_masks(normalize_uint8(rgb.permute(0, 3, 1, 2), "cuda"))
            for block in backbone.blocks[:8]:
                tokens = block(tokens)
        for name, layers in self.layers.items():
            hidden = tokens
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for block in layers:
                    hidden = block(hidden)
                patches = backbone.norm(hidden)[:, 1:].float()
            yield name, patches


def object_table(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["object"]].append(row)
    objects = sorted(grouped)
    metrics = {}
    for name in ("same", "pck", "different"):
        metrics[name] = np.asarray([
            float(np.average([item[name] for item in grouped[obj]], weights=[item["n"] for item in grouped[obj]]))
            for obj in objects
        ])
    return objects, metrics


def paired(reference, candidate, draw):
    delta = candidate - reference
    sampled = delta[draw].mean(1)
    return {
        "n": int(len(delta)),
        "point": float(delta.mean()),
        "ci95": [float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))],
        "n_up": int(np.sum(delta > 0)),
        "n_down": int(np.sum(delta < 0)),
    }


def main():
    digest = sha256(PROTOCOL)
    locked = OUT / "protocol.sha256"
    if not locked.exists():
        locked.write_text(digest + "\n")
    elif locked.read_text().strip() != digest:
        raise RuntimeError("protocol changed after the score lock")
    eligibility = json.loads((OUT / "eligibility.json").read_text())
    if not eligibility["passed"]:
        raise RuntimeError("eligibility did not pass")
    views = {}
    jobs = []
    with zipfile.ZipFile(ZIP) as archive:
        for obj_text, pairs in eligibility["pairs"].items():
            if len(pairs) < 8:
                continue
            obj_id = int(obj_text)
            for pair in pairs:
                scene = pair["scene"]
                poses = json.loads((ANN / f"{scene:06d}" / "scene_gt.json").read_text())
                infos = json.loads((ANN / f"{scene:06d}" / "scene_gt_info.json").read_text())
                cameras = json.loads((ANN / f"{scene:06d}" / "scene_camera.json").read_text())
                ends = {}
                for image_id in (pair["a"], pair["b"]):
                    key = (scene, image_id, obj_id)
                    if key not in views:
                        pose = next(row for row in poses[str(image_id)] if int(row["obj_id"]) == obj_id)
                        info = infos[str(image_id)][poses[str(image_id)].index(pose)]
                        views[key] = crop_pair(archive, scene, image_id, pose, cameras[str(image_id)], info)
                    ends[image_id] = views[key][1]
                forward = matched(ends[pair["a"]], ends[pair["b"]])
                backward = matched(ends[pair["b"]], ends[pair["a"]])
                if min(len(forward[0]), len(backward[0])) < 32:
                    raise RuntimeError(f"stored pair lost correspondences: {pair}")
                jobs.append((obj_id, (scene, pair["a"], obj_id), (scene, pair["b"], obj_id), forward, backward))
    keys = list(views)
    images = np.stack([views[key][0] for key in keys])
    gallery = {key: foreground(views[key][1]) for key in keys}
    index = {key: i for i, key in enumerate(keys)}
    names = ["frozen"] + [f"{arm}_{seed}" for seed in (0, 1, 2) for arm in ("control", "local", "global")]
    collected = {name: [] for name in names}
    collected["mef_published"] = []
    device_images = torch.from_numpy(images)
    tails = Tails(names)
    banks = {}
    for start in range(0, len(images), 16):
        batch = device_images[start:start + 16].cuda()
        for name, patches in tails.features(batch):
            banks.setdefault(name, []).append(patches.cpu())
    del tails
    torch.cuda.empty_cache()
    heads = Heads()
    for start in range(0, len(images), 16):
        batch = device_images[start:start + 16].cuda()
        for name, patches in heads.features(batch):
            if name == "mef_published":
                banks.setdefault(name, []).append(patches.cpu())
    del heads
    torch.cuda.empty_cache()
    features = {name: torch.cat(parts, 0).cuda() for name, parts in banks.items()}
    for obj_id, left, right, forward, backward in jobs:
        for name, bank in features.items():
            for source_key, target_key, uvs in ((left, right, forward), (right, left, backward)):
                row = pair_metrics(bank, index[source_key], index[target_key], uvs[0], uvs[1], torch.from_numpy(gallery[target_key]).cuda())
                row["object"] = obj_id
                collected[name].append(row)
    objects = None
    tables = {}
    for name, rows in collected.items():
        objects, tables[name] = object_table(rows)
    seed_mean = {}
    for arm in ("control", "local", "global"):
        seed_mean[arm] = {
            metric: np.mean([tables[f"{arm}_{seed}"][metric] for seed in (0, 1, 2)], axis=0)
            for metric in ("same", "pck", "different")
        }
    draw = np.random.default_rng(0).integers(0, len(objects), size=(10000, len(objects)))
    local, control, global_arm = seed_mean["local"], seed_mean["control"], seed_mean["global"]
    mef, frozen = tables["mef_published"], tables["frozen"]
    distance_control = paired(local["same"], control["same"], draw)
    distance_global = paired(local["same"], global_arm["same"], draw)
    pck_control = paired(control["pck"], local["pck"], draw)
    pck_global = paired(global_arm["pck"], local["pck"], draw)
    contraction_control = paired(
        np.zeros(len(objects)),
        (control["same"] - local["same"]) - (control["different"] - local["different"]),
        draw,
    )
    contraction_global = paired(
        np.zeros(len(objects)),
        (global_arm["same"] - local["same"]) - (global_arm["different"] - local["different"]),
        draw,
    )
    mef_gap = paired(local["same"], mef["same"], draw)
    seed_direction = {
        str(seed): {
            "below_control": bool(tables[f"local_{seed}"]["same"].mean() < tables[f"control_{seed}"]["same"].mean()),
            "below_global": bool(tables[f"local_{seed}"]["same"].mean() < tables[f"global_{seed}"]["same"].mean()),
        }
        for seed in (0, 1, 2)
    }
    checks = {
        "distance_below_control": distance_control["point"] > 0 and distance_control["ci95"][0] > 0,
        "distance_below_global": distance_global["point"] > 0 and distance_global["ci95"][0] > 0,
        "distance_at_least_0.01": min(distance_control["point"], distance_global["point"]) >= 0.01,
        "all_seeds": all(row["below_control"] and row["below_global"] for row in seed_direction.values()),
        "pck_above_control": pck_control["point"] > 0 and pck_control["ci95"][0] > 0,
        "pck_above_global": pck_global["point"] > 0 and pck_global["ci95"][0] > 0,
        "pck_at_least_0.005": min(pck_control["point"], pck_global["point"]) >= 0.005,
        "not_contraction_versus_control": contraction_control["point"] > 0 and contraction_control["ci95"][0] > 0,
        "not_contraction_versus_global": contraction_global["point"] > 0 and contraction_global["ci95"][0] > 0,
        "below_mef": mef_gap["point"] > 0 and mef_gap["ci95"][0] > 0 and mef_gap["point"] >= 0.01,
    }
    summary = {
        "frozen": {metric: float(frozen[metric].mean()) for metric in ("same", "pck", "different")},
        "control_50": {metric: float(control[metric].mean()) for metric in ("same", "pck", "different")},
        "global_50": {metric: float(global_arm[metric].mean()) for metric in ("same", "pck", "different")},
        "local_50": {metric: float(local[metric].mean()) for metric in ("same", "pck", "different")},
        "mef_published": {metric: float(mef[metric].mean()) for metric in ("same", "pck", "different")},
    }
    payload = {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "objects": objects,
        "summary": summary,
        "distance_control_minus_local": distance_control,
        "distance_global_minus_local": distance_global,
        "pck_local_minus_control": pck_control,
        "pck_local_minus_global": pck_global,
        "contraction_advantage_versus_control": contraction_control,
        "contraction_advantage_versus_global": contraction_global,
        "mef_minus_local": mef_gap,
        "seeds": seed_direction,
        "per_object": {
            name: {str(obj): {metric: float(table[metric][i]) for metric in ("same", "pck", "different")} for i, obj in enumerate(objects)}
            for name, table in {
                "frozen": frozen,
                "control_50": control,
                "global_50": global_arm,
                "local_50": local,
                "mef_published": mef,
            }.items()
        },
    }
    (OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"passed": payload["passed"], "checks": checks, "summary": summary, "seeds": seed_direction}, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
