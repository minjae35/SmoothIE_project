"""Remote two-arm supervisor. Start and resume only the registered VSR/plain pair."""

import argparse, fcntl, os, signal, subprocess, sys, time
from pathlib import Path
from prepare import OUT, V, ROOT, read, write, digest

SCRIPTS = Path(__file__).resolve().parent
ARMS = ["vsr", "geometry_control"]


def record(**data):
    import json

    with (OUT / "time_ledger.jsonl").open("a") as f:
        print(json.dumps(dict(time=time.time(), **data)), file=f, flush=True)


def group(kind, commands, deadline):
    start = time.time()
    record(event="start", kind=kind, commands=commands)
    workers = []
    files = []
    try:
        for gpu, name, script, args in commands:
            file = (OUT / (name + ".console.log")).open("a", buffering=1)
            files.append(file)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                PYTHONUNBUFFERED="1",
                PYTHONPATH="src",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                MPLBACKEND="Agg",
            )
            workers.append(
                subprocess.Popen(
                    [sys.executable, "-u", str(SCRIPTS / script), *args],
                    cwd=ROOT,
                    env=env,
                    stdout=file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        while True:
            status = [p.poll() for p in workers]
            if any(c not in [0, None] for c in status):
                raise RuntimeError(f"{kind} worker exit {status}")
            if all(c == 0 for c in status):
                break
            if kind == "train" and not (OUT / "first100_eta.json").exists():
                files_progress = [OUT / a / "seed_0/progress.json" for a in ARMS]
                if all(f.exists() for f in files_progress):
                    rows = [read(f) for f in files_progress]
                    if min(r["step"] for r in rows) >= 100:
                        remaining_seconds = max(
                            (29185 - r["step"]) * r["seconds_per_step"] for r in rows
                        )
                        write(
                            OUT / "first100_eta.json",
                            dict(
                                observations=rows,
                                remaining_training_seconds=remaining_seconds,
                                evaluation_reserve_seconds=1200,
                                budget_remaining=deadline - time.time(),
                            ),
                        )
                        if remaining_seconds + 1200 > deadline - time.time():
                            raise TimeoutError(
                                "measured ETA exceeds remaining experiment budget"
                            )
            if time.time() > deadline - 10:
                raise TimeoutError("cumulative elapsed limit")
            time.sleep(2)
    finally:
        for p in workers:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in workers:
            p.wait()
        for f in files:
            f.close()
        record(
            kind=kind,
            event="end",
            duration=time.time() - start,
            codes=[p.returncode for p in workers],
        )


def main(policy):
    assert policy in ["initial", "parent"]
    with (OUT / "driver.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(policy)


def run(policy):
    if (OUT / "completed.json").exists():
        return
    if not (OUT / "budget_lock.json").exists():
        # Include the previous diagnostic and preflight wall intervals, once per parallel group.
        prior = read(V / "final_metrics.json")["phase1_seconds"] + 1160 + 216
        start = float(
            subprocess.check_output(
                ["stat", "-c", "%W", str(OUT / "prepare.log")], text=True
            ).strip()
        )
        if (OUT / "renderer_manifest.json").exists():
            renderer = read(OUT / "renderer_manifest.json")
            start = renderer["start"] + max(0.0, time.time() - renderer["end"])
        write(
            OUT / "budget_lock.json",
            dict(
                prior_seconds=prior,
                start=start,
                deadline=start + 36000 - prior,
                cap=36000,
            ),
        )
    budget = read(OUT / "budget_lock.json")
    deadline = budget["deadline"]
    if (OUT / "calibration.json").exists():
        assert read(OUT / "calibration.json")["policy"] == policy
    while not (OUT / "renderer_manifest.json").exists():
        if time.time() > deadline:
            raise TimeoutError("renderer wait deadline")
        time.sleep(3)
    if not (OUT / "unit_test_report.json").exists():
        group("validation", [(0, "validation", "validate.py", [policy])], deadline)
    expected = read(OUT / "source_lock.json")["files"]
    for path, sha in expected.items():
        assert digest(ROOT / path) == sha, path
    for name in ["frozen", "parent"]:
        if not (OUT / f"{name}_0_metrics.json").exists():
            group("evaluate", [(0, name, "score.py", [name, "0"])], deadline)
    for e in [3, 5]:
        remaining = max(0, e * 5837 - min([state_step(a) for a in ARMS]))
        if remaining * 0.30 + 420 > deadline - time.time():
            raise TimeoutError("remaining group exceeds budget")
        if remaining:
            group(
                "train",
                [(i, a, "stage_train.py", [a, str(e)]) for i, a in enumerate(ARMS)],
                deadline,
            )
        group(
            "evaluate",
            [(i, a, "score.py", [a, str(e)]) for i, a in enumerate(ARMS)],
            deadline,
        )
        group("report", [(0, "report", "report_v3.py", [str(e)])], deadline)
    assert (OUT / "final_report_KO.md").stat().st_size > 1000
    write(
        OUT / "completed.json",
        dict(
            finished=time.time(),
            arms=ARMS,
            additional_steps=29185,
            other_arms_dispatched=False,
        ),
    )


def state_step(a):
    p = OUT / a / "seed_0"
    steps = [int(k.stem.split("_")[1]) for k in p.glob("step_*.pt")]
    return max(steps, default=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy", choices=["initial", "parent"])
    try:
        main(p.parse_args().policy)
    except Exception as exc:
        record(event="stopped", reason=str(exc))
        raise
