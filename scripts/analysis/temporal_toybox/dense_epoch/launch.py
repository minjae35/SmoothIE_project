"""Run only the three predeclared waves, plus endpoint evaluation, on two cards."""

import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from data import DEV, FIT, OUT, ROOT, STEPS, digest


HERE = Path(__file__).resolve().parent


def worker(gpu, script, args, log):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    start = time.time()
    with (OUT / log).open("a") as f:
        subprocess.run(
            [sys.executable, str(HERE / script), *args],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return dict(
        gpu=gpu, script=script, args=args, start_unix=start, stop_unix=time.time()
    )


def pair(tasks):
    with cf.ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(worker, *t) for t in tasks]
        return [f.result() for f in futures]


def train():
    if not (OUT / "timing.json").is_file() or not (OUT / "calibration.json").is_file():
        raise RuntimeError("benchmarks and fixed calibration must precede the real run")
    if (OUT / "execution.json").exists():
        raise FileExistsError("one epoch already completed")
    lock = json.loads((OUT / "protocol.json").read_text())
    timing = json.loads((OUT / "timing.json").read_text())
    assert timing["protocol_sha256"] == digest(OUT / "protocol.json")
    assert lock["fit_manifest"] == digest(FIT) and lock["dev_manifest"] == digest(
        DEV / "manifest.json"
    )
    assert lock["final_feasibility"] == digest(OUT / "final_feasibility.json")
    assert all(digest(ROOT / path) == value for path, value in lock["code"].items())
    t = time.time()
    history = []
    for wave in [
        [("C", 2919), ("L", 2919)],
        [("C", STEPS), ("N", 2919)],
        [("L", STEPS), ("N", STEPS)],
    ]:
        tasks = []
        for gpu, (arm, end) in enumerate(wave):
            if not (OUT / arm / f"dev_{end:05d}.json").exists():
                tasks.append(
                    (
                        gpu,
                        "run.py",
                        ["train", "--arm", arm, "--end", str(end)],
                        f"train_{arm}.log",
                    )
                )
        history.extend(pair(tasks))
    end = time.time()
    history.extend(
        pair(
            [
                (i, "category.py", [str(i)], f"category_{i}.log")
                for i in range(2)
                if not (OUT / f"category_features_{i}.npz").is_file()
            ]
        )
    )
    if not (OUT / "category.json").exists():
        subprocess.run(
            [sys.executable, str(HERE / "category.py"), "summary"], check=True
        )
    if not (OUT / "results.json").exists():
        subprocess.run([sys.executable, str(HERE / "summarize.py")], check=True)
    with (OUT / "execution.json").open("x") as f:
        json.dump(
            dict(
                start=t,
                last_training_and_toybox_dev=end,
                finish=time.time(),
                children=history,
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    if sys.argv[1] == "benchmark":
        pair(
            [
                (i, "run.py", ["benchmark", "--gpu", str(i)], f"benchmark_{i}.log")
                for i in range(2)
                if not (OUT / f"benchmark_{i}.json").exists()
            ]
        )
        subprocess.run(
            [sys.executable, str(HERE / "protocol.py"), "timing"], check=True
        )
    elif sys.argv[1] == "train":
        train()
    else:
        raise ValueError("expected benchmark or train")
