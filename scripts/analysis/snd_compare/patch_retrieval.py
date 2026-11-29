"""CORe50 patch matching for one frozen SnD checkpoint.

Reuses the locked sessions, categories, symmetric Chamfer, tie rule, and
object-equal aggregation. Does not retrain and does not overwrite the
existing Frozen, Control, Local, or Global scores.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "scripts/analysis/snd_compare"),
    str(ROOT / "scripts/analysis/core50_patch_retrieval"),
    str(ROOT / "src"),
]
from evaluate import Heads, FILES
from matcher import symmetric_chamfer
from smoothie.metrics.retrieval import average_precision, TIE_TOLERANCE

CACHE = Path("/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache")
LOCK = ROOT / "outputs/smoothie_analysis/selective_seed0/dev_lock.json"
RULE = ROOT / "outputs/smoothie_analysis/core50_patch_retrieval/protocol.json"
OUT = ROOT / "outputs/smoothie_analysis/snd_compare/patch"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(__import__("json").dumps(data, indent=1))
    tmp.replace(path)


@torch.inference_mode()
def run(name):
    begin = time.time()
    rule = __import__("json").loads(RULE.read_text())
    lock = __import__("json").loads(LOCK.read_text())
    assert TIE_TOLERANCE == rule["tie_tolerance"]
    rows = lock["core"]
    offset = len(lock["abo"])
    images = np.load(CACHE / "real_rgb.npy", mmap_mode="r")[offset:]
    mask = np.load(CACHE / "real_valid.npy", mmap_mode="r")[offset:]
    assert len(images) == len(rows) == rule["cost"]["frames"] and mask.all()
    heads = Heads(name, FILES[name])
    bank = torch.empty((len(rows), 576, 768), device="cuda", dtype=torch.float16)
    prior = np.load(CACHE / f"{name}_pooled.npy", mmap_mode="r")[offset:]
    parity = []
    for a in range(0, len(images), 32):
        rgb = torch.from_numpy(images[a : a + 32].copy()).cuda()
        for _, tokens in heads.features(rgb):
            unit = F.normalize(tokens, dim=-1)
            bank[a : a + len(rgb)] = unit.half()
            if a % 1024 == 0:
                pooled = F.normalize(unit.mean(1), dim=-1)
                parity.extend(F.cosine_similarity(pooled, torch.from_numpy(prior[a : a + len(rgb)].copy()).cuda(), dim=-1).cpu().tolist())
    assert min(parity) > 0.999, min(parity)
    torch.cuda.synchronize()
    encoded = time.time()
    cat = np.array([r["category"] for r in rows])
    session = np.array([r["session"] for r in rows])
    obj = np.array([r["object_id"] for r in rows])
    ap = np.full(len(rows), np.nan)
    r1 = ap.copy()
    pairs = 0
    for c in rule["categories"]:
        qi = np.flatnonzero((cat == c) & np.isin(session, rule["query_sessions"]))
        gi = np.flatnonzero((cat == c) & (session == rule["gallery_session"]))
        query = bank[qi]
        gallery = bank[gi]
        scores = torch.empty((len(qi), len(gi)), device="cuda", dtype=torch.float32)
        for a in range(0, len(qi), 8):
            for b in range(0, len(gi), 32):
                scores[a : a + 8, b : b + 32] = symmetric_chamfer(query[a : a + 8], gallery[b : b + 32])
        matrix = scores.cpu().numpy()
        assert np.isfinite(matrix).all() and np.abs(matrix).max() < 1.002
        for idx, row in zip(qi, matrix, strict=True):
            relevant = obj[gi] == obj[idx]
            buckets = np.round(row / TIE_TOLERANCE) * TIE_TOLERANCE
            order = np.lexsort((relevant.astype(np.int8), -buckets))
            ap[idx] = average_precision(relevant[order])
            r1[idx] = relevant[row >= row.max() - TIE_TOLERANCE].all()
        pairs += matrix.size
        print(name, "category", c, round(time.time() - begin, 1), flush=True)
    assert pairs == rule["cost"]["pairs"]
    per = {}
    for o in sorted(set(obj)):
        sessions = []
        for s in rule["query_sessions"]:
            ix = (obj == o) & (session == s)
            sessions.append([float(ap[ix].mean()), float(r1[ix].mean())])
        ma, ra = np.mean(sessions, axis=0)
        per[str(o)] = dict(mAP=float(ma), recall_at_1=float(ra))
    result = dict(
        arm=name,
        file=FILES[name].name,
        begin=begin,
        encoded=encoded,
        end=time.time(),
        pairs=pairs,
        per_object=per,
        mAP=float(np.mean([r["mAP"] for r in per.values()])),
        recall_at_1=float(np.mean([r["recall_at_1"] for r in per.values()])),
        prior_pooled_check_min_cosine=min(parity),
        encode_s=encoded - begin,
        eval_s=time.time() - begin,
    )
    write(OUT / name / "result.json", result)
    print(name, result["mAP"], result["recall_at_1"], result["eval_s"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    run(sys.argv[1])
