"""Snapshot tmpfs, host and cgroup-v1 limits before reserving more data."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

GIB = 2**30
CACHE = Path("/dev/shm/smoothie_surface_v1")
ROOT = Path(__file__).resolve().parents[3]
LOG = ROOT / "outputs/smoothie_analysis/surface_stage"
MAN = ROOT / "manifests/surface_stage"
CG = Path("/sys/fs/cgroup/memory")


def snapshot():
    mem = {l.split(":")[0]: int(l.split()[1])*1024 for l in Path("/proc/meminfo").read_text().splitlines() if l.endswith(" kB")}
    stat = {l.split()[0]: int(l.split()[1]) for l in (CG/"memory.stat").read_text().splitlines()}
    usage = int((CG/"memory.usage_in_bytes").read_text())
    limit = min(stat["hierarchical_memory_limit"], int((CG/"memory.limit_in_bytes").read_text()))
    shm = os.statvfs(CACHE)
    disk = os.statvfs(ROOT)
    return dict(utc=datetime.now(timezone.utc).isoformat(), host_available=mem["MemAvailable"], host_total=mem["MemTotal"],
                cgroup_limit=limit, cgroup_current=usage, cgroup_free=limit-usage, cgroup_rss=stat["total_rss"],
                cgroup_cache=stat["total_cache"], swap_total=mem["SwapTotal"], shm_free=shm.f_bavail*shm.f_frsize,
                shm_total=shm.f_blocks*shm.f_frsize, workspace_free=disk.f_bavail*disk.f_frsize,
                failcnt=int((CG/"memory.failcnt").read_text()))


def budget(extra):
    s = snapshot()
    if min(s["host_available"],s["cgroup_free"]) < extra + 64*GIB or s["shm_free"] < extra+24*GIB or s["workspace_free"] < 4*GIB:
        raise RuntimeError(f"Memory or workspace reserve reached: {s}")
    return s


if __name__ == '__main__':
    print(json.dumps(snapshot(), indent=2))
