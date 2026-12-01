"""Generate exact renderer pixels for locked fit clips. A completed clip can be reused."""

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import tempfile, hashlib, tarfile, gzip, os, time, json
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/vsr_v3"
V = ROOT / "outputs/vsr_budget_v2"
PRE = ROOT / "outputs/vsr_v3_preflight"
FIT = ROOT / "outputs/smoothie_analysis/temporal_toybox/clips.json"
DATA = Path("/workspace/datasets/toybox_restore")


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, indent=1, allow_nan=False))
    os.replace(tmp, p)


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    cv2.setNumThreads(1)
    start = time.time()
    if (OUT / "renderer_manifest.json").exists():
        return
    rows = read(FIT)["clips"]
    ts = read(V / "timestamps.json")["clips"]
    starts = np.cumsum([0] + [len(r["frames"]) for r in rows])
    pos = {
        Path(r["frames"][0]).parent.name: (int(a), int(b))
        for r, a, b in zip(rows, starts, starts[1:])
    }
    path = OUT / "renderer_rgb.npy"
    mode = "r+" if path.exists() else "w+"
    arr = np.lib.format.open_memmap(
        path, mode=mode, dtype="u1", shape=(99428, 336, 336, 3)
    )
    receipts = OUT / "clip_receipts"
    receipts.mkdir(exist_ok=True)

    def decode(payload, name):
        assert hashlib.sha256(payload).hexdigest() == ts[name]["sha256"]
        l, r = pos[name]
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(payload)
            f.flush()
            cap = cv2.VideoCapture(f.name, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            assert cap.isOpened()
            i = n = 0
            while cap.grab():
                if i % 5 == 0:
                    ok, bgr = cap.retrieve()
                    assert ok and l + n < r
                    small = cv2.cvtColor(
                        cv2.resize(bgr, (288, 162), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB,
                    )
                    arr[l + n] = np.asarray(
                        Image.fromarray(small).resize(
                            (336, 336), Image.Resampling.BILINEAR
                        )
                    )
                    n += 1
                i += 1
            cap.release()
        assert l + n == r
        write(
            receipts / (name + ".json"),
            dict(frames=n, sha256=hashlib.sha256(arr[l:r]).hexdigest()),
        )

    seen = set()
    jobs = set()
    with (
        ThreadPoolExecutor(12) as pool,
        gzip.open(DATA / "animals.tar.gz", "rb") as raw,
        tarfile.open(fileobj=raw, mode="r|", bufsize=2**20) as tar,
        tqdm(total=len(pos), desc="Preparing fit clips") as bar,
    ):
        for member in tar:
            f = Path(member.name)
            name = f.stem
            if f.suffix != ".mp4" or name not in pos:
                continue
            assert name not in seen
            seen.add(name)
            rec = receipts / (name + ".json")
            if rec.exists() and digest_slice(arr, pos[name]) == read(rec)["sha256"]:
                bar.update()
            else:
                jobs.add(pool.submit(decode, tar.extractfile(member).read(), name))
            if len(jobs) >= 16:
                done, jobs = wait(jobs, return_when=FIRST_COMPLETED)
                for j in done:
                    j.result()
                    bar.update()
            if len(seen) == len(pos):
                break
        for j in jobs:
            j.result()
            bar.update()
    assert seen == set(pos)
    arr.flush()
    keys = np.load(PRE / "raw_keys.npy")
    sparse = np.load(PRE / "raw_336.npy", mmap_mode="r")
    for sl in np.array_split(np.arange(len(keys)), 32):
        assert np.array_equal(arr[keys[sl]], sparse[sl])
    write(
        OUT / "renderer_manifest.json",
        dict(
            frames=len(arr),
            clips=len(seen),
            sparse_parity=len(keys),
            sha256=digest(path),
            start=start,
            end=time.time(),
        ),
    )


def digest_slice(arr, lr):
    return hashlib.sha256(arr[lr[0] : lr[1]]).hexdigest()


if __name__ == "__main__":
    main()
