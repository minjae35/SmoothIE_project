"""Phase one only. Two independent optimizers; both arms stop at the same endpoint."""

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from vsr_runtime import OUT, ROOT, append, read, write

HERE = Path(__file__).resolve().parent
ARMS = ("vsr", "geometry_control")


def event(name, **fields):
    append(OUT / "time_ledger.jsonl", dict(event=name, utc_unix=time.time(), **fields))


def last_history(arm):
    path = OUT / arm / "seed_0/history.jsonl"
    if not path.exists():
        return {}
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 4096))
        lines = f.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


def group(script, epoch):
    stamp = time.time()
    event("group_start", script=script, epoch=epoch)
    procs = []
    setup = read(OUT / "budget_lock.json")
    deadline = setup["deadline"]
    try:
        with ExitStack() as stack:
            for gpu, arm in enumerate(ARMS):
                log = stack.enter_context(
                    (OUT / f"{arm}_{script}_{epoch}_{int(stamp)}.log").open("x")
                )
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=str(gpu),
                    PYTHONPATH=str(ROOT / "src"),
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    PYTHONUNBUFFERED="1",
                )
                procs.append(
                    subprocess.Popen(
                        [sys.executable, str(HERE / (script + ".py")), arm, str(epoch)],
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
            next_log = 0
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (None, 0) for p in procs):
                    raise RuntimeError(
                        f"{script} {epoch} worker failed: {[p.poll() for p in procs]}"
                    )
                if time.time() > deadline - 30:
                    raise TimeoutError("phase one deadline")
                if time.time() >= next_log:
                    histories = {a: last_history(a) for a in ARMS}
                    write(
                        OUT / "progress.json",
                        dict(
                            phase=script,
                            endpoint=epoch,
                            utc_unix=time.time(),
                            elapsed_min=(time.time() - setup["start"]) / 60,
                            histories=histories,
                        ),
                        replace=True,
                    )
                    if (
                        script == "train_round"
                        and all(r.get("step", 0) >= 100 for r in histories.values())
                        and not (OUT / "first100_eta.json").exists()
                    ):
                        first = [
                            json.loads((OUT / a / "seed_0/history.jsonl").open().readline())
                            for a in ARMS
                        ]
                        rate = max(r["seconds_per_update"] for r in first)
                        remaining = read(OUT / "train_manifest.json")["steps"] * 5 - 100
                        eta = time.time() + rate * remaining + setup["reserve"]
                        write(
                            OUT / "first100_eta.json",
                            dict(
                                observed=first,
                                conservative_wall_end_unix=eta,
                                deadline=deadline,
                                seconds_per_update=rate,
                                planned_common_endpoint=5 if eta <= deadline else 3,
                            ),
                        )
                    next_log = time.time() + 30
                time.sleep(2)
            if any(p.returncode != 0 for p in procs):
                raise RuntimeError(f"{script}: {[p.returncode for p in procs]}")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            p.wait()
        event(
            "group_end",
            script=script,
            epoch=epoch,
            duration=time.time() - stamp,
            codes=[p.returncode for p in procs],
        )


def main():
    setup = read(OUT / "budget_lock.json")
    n = read(OUT / "train_manifest.json")["steps"]
    for epoch in (3, 5):
        if epoch == 5:
            dec = read(OUT / "epoch3_decision.json")
            if not dec["continue_phase1"]:
                break
            eta = read(OUT / "first100_eta.json")
            if (
                eta["planned_common_endpoint"] == 3
                or time.time() + 2 * n * eta["seconds_per_update"] + 900 > setup["deadline"]
            ):
                write(
                    OUT / "phase1_decision.json",
                    dict(epoch=3, grade="budget_limited", round2_launched=False),
                )
                break
        group("train_round", epoch)
        group("evaluate", epoch)
        group("spectrum", epoch)
        from decision import decision

        result = decision(epoch)
        event("decision", **result)
    decision_record = read(OUT / "phase1_decision.json")
    event("phase1_complete", endpoint=decision_record["epoch"], grade=decision_record["grade"])
    write(
        OUT / "progress.json",
        dict(phase="complete", utc_unix=time.time(), decision=decision_record),
        replace=True,
    )


if __name__ == "__main__":
    main()
