"""Fixed-camera rasterizer for one ABO GLB.

The image size, field of view, and light are constants. Distance is the
distance that puts the mesh bounding sphere at 17 degrees, so it is fixed by
the mesh rather than by looking at a picture. OpenGL is not available in this
container; the rasterizer is a CUDA z-buffer.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import trimesh
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[3]
IMAGE_SIZE = 768
FOV_Y_DEG = 40.0
SPHERE_DEG = 17.0
ELEVATION_DEG = 20.0
AZIMUTH0_DEG = 2.5
AMBIENT = 0.35
DIFFUSE = 0.65
LIGHT = np.array([1.0, 2.0, 1.0], dtype=np.float64)
LIGHT = LIGHT / np.linalg.norm(LIGHT)

_RASTER = None


def raster_module():
    global _RASTER
    if _RASTER is None:
        _RASTER = load(
            name="sh64_raster",
            sources=[str(ROOT / "scripts" / "experiments" / "sh64" / "sh64_raster.cu")],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _RASTER


def load_mesh(path: Path) -> dict:
    scene = trimesh.load(path, force="scene")
    vertices = []
    faces = []
    uvs = []
    normals = []
    textures = []
    factors = []
    cursor = 0
    for geometry in scene.geometry.values():
        if not isinstance(geometry, trimesh.Trimesh) or len(geometry.faces) == 0:
            continue
        points = np.asarray(geometry.vertices, dtype=np.float64)
        triangles = np.asarray(geometry.faces, dtype=np.int64)
        uv = np.asarray(geometry.visual.uv if geometry.visual.uv is not None else np.zeros((len(points), 2)), dtype=np.float64)
        normal = np.asarray(geometry.vertex_normals, dtype=np.float64)
        material = getattr(geometry.visual, "material", None)
        image = getattr(material, "baseColorTexture", None) if material is not None else None
        if image is not None:
            textures.append(np.asarray(image.convert("RGBA"), dtype=np.uint8))
            texture_index = len(textures) - 1
        else:
            texture_index = -1
        raw_factor = getattr(material, "baseColorFactor", None) if material is not None else None
        if raw_factor is None:
            factor = np.ones(3, dtype=np.float64)
        else:
            factor = np.atleast_1d(np.asarray(raw_factor, dtype=np.float64)).reshape(-1)
            if factor.size and float(np.max(factor)) > 1.5:
                factor = factor / 255.0
            factor = np.ones(3, dtype=np.float64) if factor.size < 3 else factor[:3]
        vertices.append(points)
        faces.append(triangles + cursor)
        uvs.append(uv)
        normals.append(normal)
        factors.append(np.repeat(factor.reshape(1, 3), len(points), axis=0))
        cursor += len(points)
        geometry._sh64_texture = texture_index  # noqa: SLF001
    if not faces:
        raise RuntimeError(f"{path} has no triangles")
    # Per-vertex texture index follows the concatenated geometry order.
    texture_ids = []
    for geometry in scene.geometry.values():
        if not isinstance(geometry, trimesh.Trimesh) or len(geometry.faces) == 0:
            continue
        texture_ids.append(np.full(len(geometry.vertices), geometry._sh64_texture, dtype=np.int64))
    points = np.concatenate(vertices, axis=0)
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = 0.5 * (lower + upper)
    shifted = points - center
    radius = float(np.linalg.norm(shifted, axis=1).max())
    if radius <= 0:
        raise RuntimeError(f"{path} has zero radius")
    return {
        "gltf": shifted,
        "faces": np.concatenate(faces, axis=0),
        "uv": np.concatenate(uvs, axis=0),
        "normal": np.concatenate(normals, axis=0),
        "factor": np.concatenate(factors, axis=0),
        "texture_id": np.concatenate(texture_ids, axis=0),
        "textures": textures,
        "center": center,
        "radius": radius,
    }


def camera_basis(azimuth_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(ELEVATION_DEG)
    eye = np.array(
        [
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
            math.cos(elevation) * math.cos(azimuth),
        ],
        dtype=np.float64,
    )
    forward = -eye
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, right, up, forward


def project(mesh: dict, azimuth_deg: float, size: int = IMAGE_SIZE) -> tuple[np.ndarray, float]:
    distance = mesh["radius"] / math.sin(math.radians(SPHERE_DEG))
    eye, right, up, forward = camera_basis(azimuth_deg)
    eye = eye * distance
    relative = mesh["gltf"] - eye
    z_cam = relative @ forward
    x_cam = relative @ right
    y_cam = relative @ up
    half = math.tan(math.radians(FOV_Y_DEG) / 2.0)
    x_ndc = (x_cam / z_cam) / half
    y_ndc = (y_cam / z_cam) / half
    pixel_x = (x_ndc * 0.5 + 0.5) * size
    pixel_y = (1.0 - (y_ndc * 0.5 + 0.5)) * size
    screen = np.stack([pixel_x, pixel_y, z_cam], axis=1)
    return screen, distance


def gpu_arrays(mesh: dict, device: torch.device) -> dict:
    cached = mesh.get("_gpu")
    if cached is not None and cached["device"] == device:
        return cached
    textures = []
    for image in mesh["textures"]:
        tensor = torch.from_numpy(np.ascontiguousarray(image[..., :3])).to(device)
        textures.append(tensor.permute(2, 0, 1).unsqueeze(0).float().div(255.0))
    cached = {
        "device": device,
        "faces": torch.from_numpy(mesh["faces"].astype(np.int64)).to(device),
        "uv": torch.from_numpy(mesh["uv"].astype(np.float32)).to(device),
        "normal": torch.from_numpy(mesh["normal"].astype(np.float32)).to(device),
        "factor": torch.from_numpy(mesh["factor"].astype(np.float32)).to(device),
        "gltf": torch.from_numpy(mesh["gltf"].astype(np.float32)).to(device),
        "texture_id": torch.from_numpy(mesh["texture_id"].astype(np.int64)).to(device),
        "textures": textures,
        "light": torch.tensor(LIGHT, dtype=torch.float32, device=device),
    }
    mesh["_gpu"] = cached
    return cached


def render_view(mesh: dict, azimuth_deg: float, device: torch.device) -> dict:
    screen, distance = project(mesh, azimuth_deg)
    tables = gpu_arrays(mesh, device)
    faces = tables["faces"]
    triangles = screen[mesh["faces"]].reshape(-1, 9).astype(np.float32)
    module = raster_module()
    _depth, face, bary = module.rasterize(torch.from_numpy(triangles).to(device), IMAGE_SIZE, IMAGE_SIZE)
    face = face.long()
    hit = face >= 0
    corners = faces[face.clamp(min=0)]
    weights = bary[..., None]
    uv = (tables["uv"][corners] * weights).sum(dim=2)
    normal = (tables["normal"][corners] * weights).sum(dim=2)
    factor = (tables["factor"][corners] * weights).sum(dim=2)
    position = (tables["gltf"][corners] * weights).sum(dim=2)
    texture_id = tables["texture_id"][corners[..., 0]]
    albedo = factor
    for index, texture in enumerate(tables["textures"]):
        chosen = hit & (texture_id == index)
        if not torch.any(chosen):
            continue
        samples = sample_texture_torch(texture, uv)
        albedo = torch.where(chosen[..., None], samples * factor, albedo)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    lit = AMBIENT + DIFFUSE * (normal @ tables["light"]).clamp(min=0)
    rgb = (albedo * lit[..., None]).clamp(0, 1)
    rgb = torch.where(hit[..., None], rgb, torch.ones_like(rgb))
    albedo = torch.where(hit[..., None], albedo, torch.zeros_like(albedo))
    position = torch.where(hit[..., None], position, torch.zeros_like(position))
    rgb, albedo, position, hit = fill_cracks(rgb, albedo, position, hit)
    return {
        "rgb": rgb.detach().cpu().numpy(),
        "albedo": albedo.detach().cpu().numpy(),
        "position": position.detach().cpu().numpy(),
        "mask": hit.detach().cpu().numpy(),
        "distance": distance,
        "coverage": float(hit.detach().float().mean()),
    }


def fill_cracks(rgb: torch.Tensor, albedo: torch.Tensor, position: torch.Tensor, hit: torch.Tensor):
    """Fill one-pixel mesh cracks. A pixel needs five hit neighbors, so the silhouette does not grow."""
    neighbor_hit = torch.nn.functional.conv2d(hit.float()[None, None], torch.ones(1, 1, 3, 3, device=hit.device), padding=1)
    neighbor_hit = neighbor_hit[0, 0] - hit.float()
    cracks = (~hit) & (neighbor_hit >= 5)
    kernel = torch.ones(1, 1, 3, 3, device=hit.device)
    kernel[0, 0, 1, 1] = 0
    def mean_of(image: torch.Tensor) -> torch.Tensor:
        summed = torch.nn.functional.conv2d(image.permute(2, 0, 1)[:, None] * hit.float(), kernel, padding=1)
        return summed[:, 0].permute(1, 2, 0) / neighbor_hit.clamp(min=1)[..., None]
    rgb = torch.where(cracks[..., None], mean_of(rgb), rgb)
    albedo = torch.where(cracks[..., None], mean_of(albedo), albedo)
    position = torch.where(cracks[..., None], mean_of(position), position)
    return rgb, albedo, position, hit | cracks


def sample_texture_torch(texture: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """texture is [1,3,H,W]. glTF v is top-left, grid_sample v is bottom-up."""
    grid = torch.stack([uv[..., 0] * 2 - 1, uv[..., 1] * 2 - 1], dim=-1)
    sampled = torch.nn.functional.grid_sample(texture, grid.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    return sampled[0].permute(1, 2, 0)


def sample_texture(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """glTF UV origin is the top-left of the image."""
    height, width = texture.shape[:2]
    u = np.mod(uv[:, 0], 1.0)
    v = np.mod(uv[:, 1], 1.0)
    x = u * (width - 1)
    y = v * (height - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]
    top = texture[y0, x0, :3] * (1 - wx) + texture[y0, x1, :3] * wx
    bottom = texture[y1, x0, :3] * (1 - wx) + texture[y1, x1, :3] * wx
    return ((top * (1 - wy) + bottom * wy) / 255.0).astype(np.float64)
