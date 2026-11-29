"""Acquire, inspect, and monitor the geometry-only NAVI preparation."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from resources import CACHE, LOG, MAN, budget, snapshot

here=Path(__file__).resolve().parent
source=here/"navi_panel.py"
archive=CACHE/"navi/navi_v1.5.tar.gz"
# Rehash the single existing file or resume missing ranges. No network on a cache hit.
subprocess.run([sys.executable,str(here/"acquire_navi.py")],check=True)
env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
with (LOG/"navi_pipeline.log").open("a",buffering=1) as log, (LOG/"memory.jsonl").open("a",buffering=1) as usage:
    for stage in ("index","select","maps","assess","coverage","support"):
        start=time.monotonic()
        cmd=[sys.executable,"-u",str(source),stage]
        if stage in {"coverage","support"}:
            cmd=[sys.executable,"-u",str(here/f"navi_{stage}.py")]
        proc=subprocess.Popen(cmd,stdout=log,stderr=log,env=env)
        try:
            while proc.poll() is None:
                snap=budget(0)
                snap["stage"]=stage
                try:
                    status=Path(f"/proc/{proc.pid}/status").read_text().splitlines()
                    snap["process_rss_bytes"]=int(next(x for x in status if x.startswith("VmRSS:")).split()[1])*1024
                    snap["process_peak_rss_bytes"]=int(next(x for x in status if x.startswith("VmHWM:")).split()[1])*1024
                except (FileNotFoundError,StopIteration):
                    pass
                print(json.dumps(snap),file=usage)
                time.sleep(3)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        print(stage,proc.returncode,"seconds",round(time.monotonic()-start,2),file=log)
        if proc.returncode:
            raise SystemExit(proc.returncode)

subprocess.run([sys.executable, str(here/"report_stage.py")],env=env,check=True)
