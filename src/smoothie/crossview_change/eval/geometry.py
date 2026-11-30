"""Object-frame hand joints and the reprojection check from the official loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from smoothie.crossview_change.paths import DEX_ROOT
from smoothie.crossview_change.spec import SERIALS


class _TupleLoader(yaml.SafeLoader):
    pass


_TupleLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def load_color_intrinsics(serial: str) -> dict[str, float]:
    path = DEX_ROOT / "calibration" / "intrinsics" / f"{serial}_640x480.yml"
    with open(path) as handle:
        payload = yaml.load(handle, Loader=_TupleLoader)
    color = payload["color"]
    return {key: float(color[key]) for key in ("fx", "fy", "ppx", "ppy")}


def camera_to_object(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """points [..., 3] in the camera frame. pose is the official [R|t] 3x4."""
    rotation = np.asarray(pose[:, :3], dtype=np.float64)
    translation = np.asarray(pose[:, 3], dtype=np.float64)
    return (np.asarray(points, dtype=np.float64) - translation) @ rotation


def object_to_camera(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    rotation = np.asarray(pose[:, :3], dtype=np.float64)
    translation = np.asarray(pose[:, 3], dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ rotation.T + translation


def project_points(points: np.ndarray, intrinsics: dict[str, float]) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    depth = points[..., 2]
    pixels = np.empty(points.shape[:-1] + (2,), dtype=np.float64)
    pixels[..., 0] = intrinsics["fx"] * points[..., 0] / depth + intrinsics["ppx"]
    pixels[..., 1] = intrinsics["fy"] * points[..., 1] / depth + intrinsics["ppy"]
    return pixels


def annotation_valid(joints: np.ndarray) -> bool:
    joints = np.asarray(joints)
    return bool(joints.shape == (21, 3) and np.isfinite(joints).all() and np.min(joints) > -0.5)


def read_object_joints(label_path: Path, grasp_index: int) -> np.ndarray | None:
    with np.load(label_path) as label:
        joints = label["joint_3d"][0]
        pose = label["pose_y"][grasp_index]
    if not annotation_valid(joints):
        return None
    return camera_to_object(joints, pose).astype(np.float32)


def reprojection_error(label_path: Path, serial: str) -> float | None:
    intrinsics = load_color_intrinsics(serial)
    with np.load(label_path) as label:
        joints = label["joint_3d"][0]
        observed = label["joint_2d"][0]
    if not annotation_valid(joints) or not np.isfinite(observed).all() or np.min(observed) < 0:
        return None
    predicted = project_points(joints, intrinsics)
    return float(np.linalg.norm(predicted - observed, axis=1).mean())


def main() -> None:
    errors = []
    checked = 0
    for label_path in sorted(DEX_ROOT.glob("*/*/*/*.npz")):
        if "labels_" not in label_path.name:
            continue
        serial = label_path.parent.name
        if serial not in SERIALS:
            continue
        error = reprojection_error(label_path, serial)
        checked += 1
        if error is None:
            continue
        errors.append(error)
        if len(errors) >= 40:
            break
        if checked > 400 and errors:
            break
    if not errors:
        raise SystemExit(f"no valid joints found after {checked} labels")
    median = float(np.median(errors))
    print(f"reprojection_px median={median:.3f} max={max(errors):.3f} n={len(errors)} scanned={checked}")
    if median > 5.0:
        raise SystemExit("joint_3d does not reproject with the official color intrinsics")


if __name__ == "__main__":
    main()
