"""Rank-zero status for the Formation SSL update loop (no extra GPU operations)."""
import atexit
import os
import time
from tqdm import tqdm

_bar = None
_current = None
_last_batch = None
_wait_log = None


def record_batch_wait(zero_based_step, seconds):
    global _last_batch
    _last_batch = (zero_based_step + 1, seconds)


def close():
    global _bar, _current
    if _bar is not None:
        _bar.close()
    _bar = _current = None


@atexit.register
def finish():
    close()
    if _wait_log is not None:
        _wait_log.close()


def progress(phase, arm, step, total, log, wait_seconds=None):
    global _bar, _current
    global _wait_log
    rank = os.environ.get("RANK")
    if phase == "Train" and _last_batch is not None and _last_batch[0] == step:
        wait_seconds = _last_batch[1]
        prefix = os.environ.get("SMOOTHIE_FORMATION_TELEMETRY")
        if prefix and rank is not None:
            if _wait_log is None:
                _wait_log = open(f"{prefix}.rank{rank}.csv", "a", buffering=1)
                if _wait_log.tell() == 0:
                    _wait_log.write("timestamp_unix,arm,step,data_wait_seconds\n")
            _wait_log.write(f"{time.time():.3f},{arm},{step},{wait_seconds:.6f}\n")
    if rank != "0":
        return
    key = (phase, arm)
    if key != _current:
        close()
        _bar = tqdm(total=total, initial=step-1, unit="step", dynamic_ncols=True,
                    mininterval=1, desc=f"{phase} {arm}",
                    bar_format="{desc} Step {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")
        _current = key
    metrics = {"SSL loss": f"{log['ssl']:.4f}"}
    if "r0" in log:
        metrics["A+B risk"] = f"{log['r0']:.3f}/{log['r1']:.3f}"
    if wait_seconds is not None:
        metrics["load"] = f"{1000*wait_seconds:.0f}ms"
    _bar.set_postfix(metrics, refresh=False)
    _bar.update(step-_bar.n)
    if step == total:
        close()
