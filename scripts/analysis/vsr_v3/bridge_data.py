"""Build only the already opened 24-object development panel at fixed original timestamps."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import tempfile
import cv2
import numpy as np
from PIL import Image
from prepare import OUT, digest, read
from locks import ORIGIN
import subprocess


def render(rec):
    folder = OUT / "bridge_inputs"
    folder.mkdir(exist_ok=True)
    name = rec["stem"]
    p = folder / (name + ".npz")
    if p.exists():
        return
    src = ORIGIN / "source_clips" / (name + ".mp4")
    assert digest(src) == rec["raw_sha"]
    keys = sorted(
        {t for ws in rec["windows"].values() for w in ws for t in w}
        | {c + h for c in rec["centers"] for h in [0, 5, 10, 15, 20]}
    )
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "2",
                "-i",
                str(src),
                "-filter_threads",
                "1",
                "-vf",
                r"select=not(mod(n\,5)),scale=336:336:flags=bilinear",
                "-vsync",
                "vfr",
                "-threads",
                "1",
                str(Path(td) / "%04d.jpg"),
            ],
            check=True,
        )
        jpg = np.stack(
            [
                np.asarray(
                    Image.open(Path(td) / f"{1 + t // 5:04d}.jpg").convert("RGB")
                )
                for t in keys
            ]
        )
    cap = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    low = []
    for i in range(keys[-1] + 1):
        assert cap.grab()
        if i in keys:
            ok, bgr = cap.retrieve()
            assert ok
            sm = cv2.cvtColor(
                cv2.resize(bgr, (288, 162), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            low.append(
                np.asarray(
                    Image.fromarray(sm).resize((336, 336), Image.Resampling.BILINEAR)
                )
            )
    cap.release()
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, keys=keys, jpeg=jpg, raw=low)
    os.replace(tmp, p)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(render, read(OUT / "evaluation_lock.json")["bridge"]))
