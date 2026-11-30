"""Walking Tours clips, shared geometric transforms, and the paired manifest."""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageFilter, ImageOps
from torchvision.transforms import functional as TF

from smoothie.root import repo_root

ROOT = repo_root()
CONFIG = ROOT / "configs" / "track_guided_ssl_v1.yaml"
DATASETS = ROOT / "configs" / "datasets.yaml"
RUN = ROOT / "outputs" / "track_guided_ssl_v1"

VIDEOS = (
    ("Amsterdam", "E07rTPgIvn0"),
    ("Bangkok", "hUGcHvN4mME"),
    ("ChiangMai", "jyxIRzlkO_g"),
    ("Istanbul", "mA9lYWyXMYU"),
    ("KualaLumpur", "yLTycPjm0nk"),
    ("Singapore", "aUJl46bEWYo"),
    ("Stockholm", "Jr9x-RB4E1U"),
    ("Wildlife", "YcI_UXfMTgo"),
    ("Venice", "fGX0Te6pFvk"),
    ("Zurich", "_NmYvuEILw4"),
)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def limit_threads(count: int = 4) -> None:
    """Tiny tensor ops oversubscribe this machine and become slower, not faster."""
    torch.set_num_threads(count)


def load_config() -> dict:
    with open(CONFIG) as handle:
        return yaml.safe_load(handle)


def dataset_roots() -> dict:
    with open(DATASETS) as handle:
        return yaml.safe_load(handle)


def walking_root() -> Path:
    return Path(dataset_roots()["walking_tours"])


def checkpoint_path() -> Path:
    return Path(dataset_roots()["dino_vits16"])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def block_role(video_id: str, block_id: int, fraction: float = 0.1) -> str:
    text = f"{video_id}:{block_id}:smoothie-v1".encode()
    value = int.from_bytes(hashlib.sha256(text).digest()[:8], "big") / 2**64
    return "diagnostic" if value < fraction else "train"


def probe_video(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    rate = stream.get("avg_frame_rate") or stream["r_frame_rate"]
    num, den = (int(part) for part in rate.split("/"))
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": num / den,
        "frames": int(stream["nb_frames"]) if stream.get("nb_frames") not in (None, "N/A") else None,
        "duration": float(stream["duration"]) if stream.get("duration") not in (None, "N/A") else None,
    }


def stamp_extract(source: Path, destination: Path) -> dict:
    info = probe_video(source)
    count = len(list(destination.glob("*.jpg")))
    limit = 1.5 / info["fps"]
    record = {
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "width": info["width"],
        "height": info["height"],
        "fps": info["fps"],
        "duration": info["duration"],
        "stored_frames": count,
        "selection": "ffmpeg_fps_2_nearest_source_frame",
        "max_snap_error_seconds": 0.5 / info["fps"],
        "error_limit_seconds": limit,
        "snap_within_limit": (0.5 / info["fps"]) <= limit,
        "complete": True,
        "sha256": sha256_file(source),
    }
    if not record["snap_within_limit"]:
        raise RuntimeError(f"nearest-frame error exceeds the manifest limit for {source.name}")
    expected = int(round((info["duration"] or 0) * 2))
    if info["duration"] and abs(count - expected) > 4:
        raise RuntimeError(f"{source.name} stored {count} frames, expected about {expected}")
    (destination / "extract.json").write_text(json.dumps(record, indent=2))
    return record


def extract_video(source: Path, destination: Path, short_side: int = 512) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / "extract.json"
    info = probe_video(source)
    if marker.is_file():
        stored = json.loads(marker.read_text())
        if stored.get("source_bytes") == source.stat().st_size and stored.get("complete"):
            return stored
    elif any(destination.glob("*.jpg")):
        return stamp_extract(source, destination)
    scale = f"scale='if(gt(iw,ih),-2,{short_side})':'if(gt(iw,ih),{short_side},-2)'"
    pattern = destination / "%06d.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(source), "-vf", f"fps=2,{scale}", "-start_number", "0", "-q:v", "3", str(pattern)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    count = len(list(destination.glob("*.jpg")))
    limit = 1.5 / info["fps"]
    record = {
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "width": info["width"],
        "height": info["height"],
        "fps": info["fps"],
        "duration": info["duration"],
        "stored_frames": count,
        "selection": "ffmpeg_fps_2_nearest_source_frame",
        "max_snap_error_seconds": 0.5 / info["fps"],
        "error_limit_seconds": limit,
        "snap_within_limit": (0.5 / info["fps"]) <= limit,
        "complete": True,
    }
    if not record["snap_within_limit"]:
        raise RuntimeError(f"nearest-frame error exceeds the manifest limit for {source.name}")
    marker.write_text(json.dumps(record, indent=2))
    return record


def _scene_candidates(frame_dir: Path, threshold: float = 0.35) -> list[int]:
    paths = sorted(frame_dir.glob("*.jpg"))
    cuts = []
    previous = None
    for index, path in enumerate(paths):
        image = TF.to_tensor(Image.open(path).convert("RGB").resize((32, 32)))
        if previous is not None and float((image - previous).abs().mean()) >= threshold:
            cuts.append(index)
        previous = image
    return cuts


def build_clip_manifest(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    root = walking_root()
    frames_root = root / "frames"
    out = RUN / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "clips.json"
    videos = []
    clips = []
    for city, video_id in VIDEOS:
        frame_dir = frames_root / city
        extract = frame_dir / "extract.json"
        if not extract.is_file():
            continue
        meta = json.loads(extract.read_text())
        if not meta.get("snap_within_limit"):
            raise RuntimeError(f"manifest error on {video_id}")
        count = int(meta["stored_frames"])
        cut_path = out / f"cuts_{video_id}.json"
        if cut_path.is_file() and json.loads(cut_path.read_text()).get("stored_frames") == count:
            cuts = set(json.loads(cut_path.read_text())["unconfirmed_candidate_frames"])
        else:
            cuts = set(_scene_candidates(frame_dir))
            cut_path.write_text(json.dumps({"stored_frames": count, "unconfirmed_candidate_frames": sorted(cuts)}))
        for start_index in range(count):
            needed = [start_index + int(round(second * cfg["store_fps"])) for second in (0, 1, 2, 3)]
            if needed[-1] >= count:
                break
            if any(frame in cuts for frame in needed[1:]):
                # An unconfirmed cut is recorded, not removed. Confirmed cuts are a separate file.
                pass
            pts = [index / cfg["store_fps"] for index in needed]
            blocks = {int(item // cfg["block_seconds"]) for item in pts}
            boundary = False
            for item in pts:
                edge = min(item % cfg["block_seconds"], cfg["block_seconds"] - (item % cfg["block_seconds"]))
                if edge <= cfg["boundary_exclusion_seconds"]:
                    boundary = True
            role = block_role(video_id, int(pts[0] // cfg["block_seconds"]), cfg["diagnostic_block_fraction"])
            if len(blocks) > 1:
                role = "boundary"
                boundary = True
            clips.append({
                "video_id": video_id,
                "city": city,
                "frames": needed,
                "pts": pts,
                "role": "boundary" if boundary else role,
                "crosses_unconfirmed_cut": any(frame in cuts for frame in needed[1:]),
            })
        videos.append({"city": city, "video_id": video_id, **meta})
    confirmed = out / "confirmed_cuts.json"
    if confirmed.is_file():
        banned = json.loads(confirmed.read_text())
    else:
        banned = {}
        confirmed.write_text("{}\n")
    for clip in clips:
        key = clip["video_id"]
        if any(frame in set(banned.get(key, [])) for frame in clip["frames"]):
            clip["role"] = "technical_exclusion"
    payload = {"videos": videos, "clips": clips, "confirmed_cuts_are_empty_until_reviewed": banned == {}}
    destination.write_text(json.dumps(payload))
    return payload


def load_manifest() -> dict:
    return json.loads((RUN / "manifests" / "clips.json").read_text())


def _rrc_box(height: int, width: int, scale: tuple[float, float], rng: random.Random) -> tuple[int, int, int, int]:
    area = height * width
    for _ in range(10):
        target = area * rng.uniform(*scale)
        aspect = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        box_w = int(round(math.sqrt(target * aspect)))
        box_h = int(round(math.sqrt(target / aspect)))
        if 0 < box_w <= width and 0 < box_h <= height:
            top = rng.randrange(0, height - box_h + 1)
            left = rng.randrange(0, width - box_w + 1)
            return top, left, box_h, box_w
    return 0, 0, height, width


def _color(image: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.8:
        ops = ["brightness", "contrast", "saturation", "hue"]
        rng.shuffle(ops)
        for name in ops:
            if name == "brightness":
                image = TF.adjust_brightness(image, rng.uniform(0.6, 1.4))
            elif name == "contrast":
                image = TF.adjust_contrast(image, rng.uniform(0.6, 1.4))
            elif name == "saturation":
                image = TF.adjust_saturation(image, rng.uniform(0.8, 1.2))
            else:
                image = TF.adjust_hue(image, rng.uniform(-0.1, 0.1))
    if rng.random() < 0.2:
        image = TF.to_grayscale(image, num_output_channels=3)
    return image


def _blur(image: Image.Image, rng: random.Random, probability: float) -> Image.Image:
    if rng.random() <= probability:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.1, 2.0)))
    return image


def _normalize(image: Image.Image) -> torch.Tensor:
    tensor = TF.to_tensor(image)
    return TF.normalize(tensor, MEAN, STD)


def augment_clip(frames: list[Image.Image], rng: random.Random, cfg: dict | None = None) -> dict:
    """One shared 300 window, then stream-wise crops fixed across the four frames."""
    cfg = cfg or load_config()
    window = cfg["window_size"]
    top, left, height, width = _rrc_box(frames[0].height, frames[0].width, (0.4, 1.0), rng)
    windows = [TF.resized_crop(frame, top, left, height, width, [window, window], Image.BICUBIC) for frame in frames]
    globals_box = [_rrc_box(window, window, (0.4, 1.0), rng) for _ in range(cfg["global_crops"])]
    locals_box = [_rrc_box(window, window, (0.05, 0.4), rng) for _ in range(cfg["local_crops"])]
    global_flip = [rng.random() < 0.5 for _ in range(cfg["global_crops"])]
    local_flip = [rng.random() < 0.5 for _ in range(cfg["local_crops"])]
    # Color, blur, and solarization are drawn once per stream and shared over time.
    global_views = []
    for stream, box in enumerate(globals_box):
        painted = []
        for frame in windows:
            crop = TF.resized_crop(frame, *box, [cfg["global_size"], cfg["global_size"]], Image.BICUBIC)
            if global_flip[stream]:
                crop = TF.hflip(crop)
            crop = _color(crop, rng)
            crop = _blur(crop, rng, 1.0 if stream == 0 else 0.1)
            if stream == 1 and rng.random() < 0.2:
                crop = ImageOps.solarize(crop)
            painted.append(_normalize(crop))
        global_views.append(torch.stack(painted))
    local_views = []
    for stream, box in enumerate(locals_box):
        painted = []
        for frame in windows:
            crop = TF.resized_crop(frame, *box, [cfg["local_size"], cfg["local_size"]], Image.BICUBIC)
            if local_flip[stream]:
                crop = TF.hflip(crop)
            crop = _color(crop, rng)
            crop = _blur(crop, rng, 0.5)
            painted.append(_normalize(crop))
        local_views.append(torch.stack(painted))
    return {
        "global": torch.stack(global_views),
        "local": torch.stack(local_views),
        "window_box": (top, left, height, width),
        "global_boxes": globals_box,
        "global_flip": global_flip,
    }


def open_clip(clip: dict) -> list[Image.Image]:
    directory = walking_root() / "frames" / clip["city"]
    images = []
    for index in clip["frames"]:
        path = directory / f"{index:06d}.jpg"
        last = None
        for _ in range(3):
            try:
                with Image.open(path) as handle:
                    images.append(handle.convert("RGB"))
                last = None
                break
            except (OSError, Image.UnidentifiedImageError) as exc:
                last = exc
        if last is not None:
            raise RuntimeError(f"failed to read {path} after 3 attempts") from last
    return images


class ClipSampler:
    def __init__(self, clips: list[dict], seed: int, role: str = "train"):
        chosen = [clip for clip in clips if clip["role"] == role]
        self.by_video: dict[str, list[dict]] = {}
        for clip in chosen:
            self.by_video.setdefault(clip["video_id"], []).append(clip)
        self.video_ids = sorted(self.by_video)
        if not self.video_ids:
            raise RuntimeError(f"no clips with role {role}")
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

    def _rng(self) -> random.Random:
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.generator).item())
        return random.Random(seed)

    def next_clips(self, count: int) -> list[dict]:
        chosen = []
        for _ in range(count):
            video = self.video_ids[int(torch.randint(0, len(self.video_ids), (1,), generator=self.generator))]
            pool = self.by_video[video]
            index = int(torch.randint(0, len(pool), (1,), generator=self.generator))
            chosen.append(pool[index])
        return chosen

    def batch(self, count: int, cfg: dict) -> dict:
        clips = self.next_clips(count)
        globals_, locals_ = [], []
        for clip in clips:
            views = augment_clip(open_clip(clip), self._rng(), cfg)
            globals_.append(views["global"])
            locals_.append(views["local"])
        return {
            "global": torch.stack(globals_),
            "local": torch.stack(locals_),
            "clips": clips,
        }

    def state(self) -> torch.Tensor:
        return self.generator.get_state()

    def load_state(self, state: torch.Tensor) -> None:
        self.generator.set_state(state)


def head_selection(seed: int, regions: int = 3, choices: int = 6) -> list[int]:
    rng = random.Random(seed)
    return sorted(rng.sample(range(choices), regions))


def eval_tensor(image: Image.Image) -> torch.Tensor:
    """Short side 256, bicubic, then a 224 center crop. ImageNet normalized."""
    width, height = image.size
    if height <= width:
        new_h, new_w = 256, int(round(width * 256 / height))
    else:
        new_w, new_h = 256, int(round(height * 256 / width))
    resized = TF.resize(image, [new_h, new_w], interpolation=Image.BICUBIC)
    top = max((new_h - 224) // 2, 0)
    left = max((new_w - 224) // 2, 0)
    crop = TF.crop(resized, top, left, 224, 224)
    return _normalize(crop)


def prepare_available() -> list[str]:
    root = walking_root()
    raw = root / "raw"
    frames = root / "frames"
    done = []
    for city, video_id in VIDEOS:
        source = raw / f"{city}.mp4"
        if not source.is_file() or source.stat().st_size < 1_000_000:
            continue
        record = extract_video(source, frames / city)
        record["city"] = city
        record["video_id"] = video_id
        if "sha256" not in record:
            record["sha256"] = sha256_file(source)
            (frames / city / "extract.json").write_text(json.dumps(record, indent=2))
        done.append(city)
    if done:
        build_clip_manifest()
    return done


if __name__ == "__main__":
    finished = prepare_available()
    print("prepared", finished)
