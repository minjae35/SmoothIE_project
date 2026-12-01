"""Lock calibration, evaluation windows and schedules before candidate outcomes."""

from pathlib import Path
import numpy as np
from prepare import FIT, OUT, PRE, ROOT, V, digest, read, write

DOC = ROOT / "docs/plans/SmoothIE_VSR_v3_FINAL_2026-11-30_KO (1).md"
ORIGIN = ROOT / "outputs/vsr_smoothness_origin"


def balanced(ids, e, tag):
    flags = np.zeros(99428, bool)
    flags[np.random.default_rng([31053, e, tag]).permutation(ids)[: len(ids) // 2]] = (
        True
    )
    return flags


def schedules():
    clips = read(FIT)["clips"]
    ts = read(V / "timestamps.json")["clips"]
    starts = np.cumsum([0] + [len(r["frames"]) for r in clips])
    interior = []
    summary = []
    objects = np.concatenate(
        [
            np.repeat(r["category"] + "/" + r["object_id"], len(r["frames"]))
            for r in clips
        ]
    )
    for i, r in enumerate(clips):
        t = np.asarray(ts[Path(r["frames"][0]).parent.name]["sampled_pts"])
        cc = np.arange(6, len(t) - 6)
        gaps = np.diff(t[cc[:, None] + np.arange(-6, 7, 3)], axis=1)
        interior.extend(starts[i] + cc[np.all(abs(gaps - 15015) <= 150, 1)])
    for e in range(5):
        with np.load(V / f"schedule_{e}.npz") as f:
            gr = f["groups"]
            sign = f["signs"][:, 0]
        ids = np.sort(gr[gr >= 0])
        assert len(np.unique(ids)) == len(ids) == 93388
        assert all(len(set(objects[g[g >= 0]])) == sum(g >= 0) for g in gr)
        stride = (1 + 2 * balanced(interior, e, 1)).astype("u1")
        l = balanced(ids, e, 2)
        r = balanced(ids, e, 3)
        ix = np.column_stack(
            [ids[:, None] + stride[ids, None] * np.arange(-2, 3), ids + 4 * sign[ids]]
        )
        assert (
            not np.diff(np.searchsorted(starts, ix, side="right"), axis=1).any()
            and not (ix[:, :5] == ix[:, 5:]).any()
        )
        dest = OUT / f"schedule_{e}.npz"
        if not dest.exists():
            np.savez(dest, stride=stride, local=l, reference=r)
        with np.load(dest) as f:
            assert all(
                np.array_equal(f[k], v)
                for k, v in zip(["stride", "local", "reference"], [stride, l, r])
            )
        summary.append(
            dict(
                epoch=e + 1,
                source=digest(V / f"schedule_{e}.npz"),
                assignment=digest(dest),
                coarse=int((stride[ids] == 3).sum()),
                local_raw=int(l[ids].sum()),
                ref_raw=int(r[ids].sum()),
                cross_renderer=int((l[ids] != r[ids]).sum()),
                by_motion={},
            )
        )
        for i, clip in enumerate(clips):
            key = Path(clip["frames"][0]).parent.name.split("_")[-1]
            sub = ids[(ids >= starts[i]) & (ids < starts[i + 1])]
            counts = summary[-1]["by_motion"].setdefault(key, [0, 0])
            counts[0] += int(sum(stride[sub] == 1))
            counts[1] += int(sum(stride[sub] == 3))
        if e == 0:
            with np.load(PRE / "schedule.npz") as f:
                c = gr[:32]
                assert np.array_equal(f["scale"], stride[c])
                assert np.array_equal(f["raw"][:, :, 0], l[c]) and np.array_equal(
                    f["raw"][:, :, 5], r[c]
                )
    write(
        OUT / "input_manifest.json",
        dict(
            epochs=summary,
            centers=93388,
            steps=5837,
            fit=digest(FIT),
            timestamps=digest(V / "timestamps.json"),
            coarse_eligible=len(interior),
        ),
    )


def evaluation():
    records = []
    for row in read(ORIGIN / "alignment.json"):
        stem = row["stem"]
        n = row["n"]
        with np.load(ORIGIN / "aligned" / (stem + ".npz")) as f:
            c = f["rounded"]
        windows = {
            str(h): [
                list(map(int, k + np.arange(-2, 3) * h))
                for k in c
                if k - 2 * h >= 0 and k + 2 * h < n
            ]
            for h in [5, 15]
        }
        assert all(len(w) == 6 for w in windows.values())
        records.append(
            dict(
                stem=stem,
                obj="/".join(stem.split("_")[:2]),
                windows=windows,
                centers=c.tolist(),
                raw_sha=digest(ORIGIN / "source_clips" / (stem + ".mp4")),
            )
        )
    assert len(records) == 24
    write(
        OUT / "evaluation_lock.json",
        dict(
            bridge=records,
            open_panel_lock=digest(V / "evaluation_lock.json"),
            main_epochs=[3, 5],
            primary=5,
            bootstrap_seed=0,
            draws=10000,
            main="CORe50 mAP",
            routing_delta=0.005,
            parent_noninferiority=-0.002,
            D=0.95,
            E=0.90,
            J=0.90,
            readouts=["valid", "all"],
            sealed=["ALOI", "CUTE", "MOCHI"],
            arms=["vsr", "geometry_control"],
        ),
    )


if __name__ == "__main__":
    schedules()
    evaluation()
