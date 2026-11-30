"""Stage runner. Later stages stay closed unless the frozen decision file says go."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from smoothie.crossview_change.io_utils import read_json, write_json
from smoothie.crossview_change.paths import DECISION_DIR, ROOT, RUN
from smoothie.crossview_change.spec import load_config


def _child_env() -> dict:
    env = os.environ.copy()
    src = str(ROOT / "src")
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src if not previous else src + os.pathsep + previous
    return env


def _python(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=_child_env())


def stage_signal() -> None:
    _python("-m", "smoothie.crossview_change.data.build_manifest")
    first = subprocess.Popen(
        [sys.executable, "-m", "smoothie.crossview_change.features.cache_frozen", "--gpu", "0", "--shard", "0", "--shards", "2"],
        cwd=ROOT,
        env=_child_env(),
    )
    second = subprocess.Popen(
        [sys.executable, "-m", "smoothie.crossview_change.features.cache_frozen", "--gpu", "1", "--shard", "1", "--shards", "2"],
        cwd=ROOT,
        env=_child_env(),
    )
    first.wait()
    second.wait()
    if first.returncode or second.returncode:
        raise SystemExit("feature cache failed")
    _python("-m", "smoothie.crossview_change.targets.fit_change_mcca")
    _python("-m", "smoothie.crossview_change.targets.calibrate_modes")
    calibration = read_json(RUN / "targets" / "calibration.json")
    decision = {
        "stage": "signal",
        "status": "signal_pass" if calibration["status"] == "signal_pass" else "signal_failed",
        "rank": calibration.get("rank", 0),
        "detail": calibration["status"],
    }
    write_json(DECISION_DIR / "signal.json", decision)
    print(decision)


def stage_pilot(config: dict) -> None:
    signal = read_json(DECISION_DIR / "signal.json")
    if signal["status"] != "signal_pass":
        raise SystemExit(signal["status"])
    _python("-m", "smoothie.crossview_change.targets.build_shared_kernel")
    started = time.perf_counter()
    # Two arms at once, then the third on the freed GPU. Same 20k schedule, pilot prefix only.
    first = subprocess.Popen(
        [sys.executable, "-m", "smoothie.crossview_change.train_projection", "--arm", "single_view", "--seed", "17", "--steps", str(config["pilot_steps"]), "--gpu", "0"],
        cwd=ROOT,
        env=_child_env(),
    )
    second = subprocess.Popen(
        [sys.executable, "-m", "smoothie.crossview_change.train_projection", "--arm", "level_mcca", "--seed", "17", "--steps", str(config["pilot_steps"]), "--gpu", "1"],
        cwd=ROOT,
        env=_child_env(),
    )
    first.wait()
    second.wait()
    if first.returncode or second.returncode:
        raise SystemExit("pilot arm failed")
    _python("-m", "smoothie.crossview_change.train_projection", "--arm", "crossview_change", "--seed", "17", "--steps", str(config["pilot_steps"]), "--gpu", "0")
    write_json(DECISION_DIR / "pilot_timing.json", {"training_wall_seconds": time.perf_counter() - started})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default=str(ROOT / "configs" / "smoothie_crossview_change_v1.yaml"))
    parser.add_argument("--stage", required=True, choices=["signal", "pilot", "pilot_eval", "main", "replicate", "final_eval"])
    args = parser.parse_args()
    config = load_config(args.spec)
    Path(RUN).mkdir(parents=True, exist_ok=True)
    if args.stage == "signal":
        stage_signal()
        return
    if args.stage == "pilot":
        stage_pilot(config)
        return
    if args.stage == "pilot_eval":
        _python("-m", "smoothie.crossview_change.eval.pilot_eval")
        return
    if args.stage in {"main", "replicate", "final_eval"}:
        decision = DECISION_DIR / ("pilot.json" if args.stage == "main" else "main.json")
        if not decision.is_file() or read_json(decision).get("status") != "go":
            raise SystemExit(f"{args.stage} is closed until {decision.name} says go")
    raise SystemExit(f"{args.stage} is implemented after the pilot decision")


if __name__ == "__main__":
    main()
