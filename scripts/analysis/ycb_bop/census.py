"""Geometry-only eligibility of the YCB-Video BOP'19 subset. No model features."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path("/workspace/SmoothIE_project")
OUT = ROOT / "outputs/smoothie_analysis/ycb_bop_confirm"
ZIP = Path("/tmp/ycbv/ycbv_test_bop19.zip")
ANN = Path("/tmp/ycbv/ann/test")
TARGETS = Path("/tmp/ycbv/ycbv/test_targets_bop19.json")
N = 336
P = 14
SYM = {1, 13, 14, 16, 18, 19, 20, 21}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def camera_center(pose: dict) -> np.ndarray:
    rotation = np.asarray(pose["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
    translation = np.asarray(pose["cam_t_m2c"], dtype=np.float64)
    center = -rotation.T @ translation
    return center / np.linalg.norm(center)


def angle(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(left, right), -1.0, 1.0))))


def load_gray(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    raw = np.frombuffer(zf.read(name), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(name)
    return image


def crop_view(zf: zipfile.ZipFile, scene: int, image_id: int, instance: int, pose: dict, camera: dict, info: dict):
    if info["visib_fract"] < 0.5:
        return None
    stem = f"test/{scene:06d}"
    mask = load_gray(zf, f"{stem}/mask_visib/{image_id:06d}_{instance:06d}.png") > 0
    depth = load_gray(zf, f"{stem}/depth/{image_id:06d}.png").astype(np.float64) * float(camera["depth_scale"])
    ys, xs = np.where(mask)
    if len(xs) < 32:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    side = int(np.ceil(1.25 * max(x1 - x0, y1 - y0)))
    left = (x0 + x1 - side) // 2
    top = (y0 + y1 - side) // 2
    scale = N / side
    intr = np.asarray(camera["cam_K"], dtype=np.float64).reshape(3, 3)
    fx = intr[0, 0] * scale
    fy = intr[1, 1] * scale
    cx = (intr[0, 2] - left) * scale
    cy = (intr[1, 2] - top) * scale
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
    return cropped_depth, cropped_mask, safe, np.array([fx, fy, cx, cy]), rotation, translation


def correspondences(source, target) -> int:
    depth, mask, safe, intr, rotation, translation = source
    depth2, mask2, safe2, intr2, rotation2, translation2 = target
    yy, xx = np.mgrid[2:N:4, 2:N:4]
    pick = mask[yy, xx]
    x = xx[pick]
    y = yy[pick]
    if len(x) == 0:
        return 0
    uv = np.column_stack((x + 0.5, y + 0.5))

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
    if len(chosen) == 0:
        return 0
    graph = csr_matrix((np.ones(len(chosen), np.int32), (source_ids[chosen], target_ids[chosen])), shape=((N // P) ** 2, (N // P) ** 2))
    matched = maximum_bipartite_matching(graph, perm_type="column")
    return int((matched >= 0).sum())


def main() -> None:
    targets = json.loads(TARGETS.read_text())
    selected = defaultdict(set)
    for row in targets:
        selected[row["scene_id"]].add(row["im_id"])
    views = defaultdict(list)
    with zipfile.ZipFile(ZIP) as archive:
        for scene_dir in sorted(ANN.iterdir()):
            scene = int(scene_dir.name)
            poses = json.loads((scene_dir / "scene_gt.json").read_text())
            infos = json.loads((scene_dir / "scene_gt_info.json").read_text())
            cameras = json.loads((scene_dir / "scene_camera.json").read_text())
            for image_id in sorted(selected[scene]):
                for instance, (pose, info) in enumerate(zip(poses[str(image_id)], infos[str(image_id)])):
                    obj_id = int(pose["obj_id"])
                    if obj_id in SYM:
                        continue
                    packed = crop_view(archive, scene, image_id, instance, pose, cameras[str(image_id)], info)
                    if packed is None:
                        continue
                    views[obj_id].append({
                        "scene": scene,
                        "image": image_id,
                        "center": camera_center(pose),
                        "view": packed,
                    })
        kept = {}
        tested = {}
        for obj_id, frames in sorted(views.items()):
            candidates = []
            for left in range(len(frames)):
                for right in range(left + 1, len(frames)):
                    if frames[left]["scene"] != frames[right]["scene"]:
                        continue
                    gap = angle(frames[left]["center"], frames[right]["center"])
                    if 2.0 <= gap < 10.0:
                        a, b = sorted((frames[left]["image"], frames[right]["image"]))
                        candidates.append((sha(f"{frames[left]['scene']:06d}/{a:06d}|{b:06d}"), left, right, gap))
            candidates.sort()
            passed = []
            checked = 0
            for _digest, left, right, gap in candidates:
                checked += 1
                forward = correspondences(frames[left]["view"], frames[right]["view"])
                backward = correspondences(frames[right]["view"], frames[left]["view"])
                if min(forward, backward) >= 32:
                    passed.append({
                        "scene": frames[left]["scene"],
                        "a": frames[left]["image"],
                        "b": frames[right]["image"],
                        "angle": gap,
                        "n_ab": forward,
                        "n_ba": backward,
                    })
                if len(passed) == 16:
                    break
            kept[str(obj_id)] = passed
            tested[str(obj_id)] = {"candidates": len(candidates), "checked": checked, "frames": len(frames), "eligible": len(passed)}
            print(json.dumps({"object": obj_id, **tested[str(obj_id)]}), flush=True)
    eligible = [int(obj_id) for obj_id, rows in kept.items() if len(rows) >= 8]
    payload = {
        "passed": len(eligible) >= 8,
        "eligible_objects": eligible,
        "tested": tested,
        "pairs": kept,
        "model_scores": 0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eligibility.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"passed": payload["passed"], "eligible": eligible, "tested": tested}, indent=2), flush=True)


if __name__ == "__main__":
    main()
