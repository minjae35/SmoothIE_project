"""Paired development analysis and unattended research handoff."""

import json
import time
import numpy as np
from prepare import OUT, ROOT, V, read, write
import sys

sys.path.insert(0, str(ROOT / "scripts/analysis/vsr_budget"))
from decision import contrast, RATIOS


ARMS = ["vsr", "geometry_control"]


def history(a):
    rows = [
        json.loads(line)
        for line in (OUT / a / "seed_0/history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return sorted({r["step"]: r for r in rows}.values(), key=lambda r: r["step"])


def draw(e):
    sys.path.append("/tmp/smoothie_epoch1_plot_deps")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for arm in ARMS:
        rr = history(arm)
        for ax, k in zip(
            axes.flat,
            ["loss", "C", "D_weighted", "E_weighted", "J_weighted", "gradient_norm"],
        ):
            ax.plot([v["epoch"] for v in rr], [v[k] for v in rr], label=arm)
            ax.set_title(k)
            ax.set_xlabel("Additional epoch")
    axes.flat[0].legend()
    fig.savefig(OUT / f"learning_curve_{e}.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for arm in ARMS:
        for ax, key in zip(axes, ["map", "D", "toy_J"]):
            points = [(0, read(OUT / "parent_0_metrics.json"))] + [
                (ee, read(OUT / f"{arm}_{ee}_metrics.json")) for ee in [3, 5] if ee <= e
            ]
            ax.plot(
                [ep for ep, _ in points],
                [np.mean(list(v["per_unit"][key].values())) for _, v in points],
                "-o",
                label=arm,
            )
            ax.set_title(key)
            ax.set_xlabel("Additional epoch")
    axes[0].legend()
    fig.savefig(OUT / f"development_curve_{e}.png")
    plt.close(fig)


def main(e):
    results = {
        k: read(OUT / f"{k}_{e if k in ARMS else 0}_metrics.json")
        for k in [*ARMS, "parent", "frozen"]
    }
    labels = {
        r["family"]: r["product_type"]
        for r in read(ROOT / "outputs/smoothie_analysis/selective_seed0/dev_lock.json")[
            "cat"
        ]
    }
    effects = {}

    def spectrum(k):
        p = (
            (OUT / f"{k}_5_spectrum.npy")
            if k in ARMS
            else V
            / (
                "frozen_0_spectrum.npy"
                if k == "frozen"
                else "geometry_control_5_spectrum.npy"
            )
        )
        return np.load(p, mmap_mode="r")

    for left, right in [
        ("vsr", "frozen"),
        ("geometry_control", "frozen"),
        ("vsr", "geometry_control"),
        ("vsr", "parent"),
        ("geometry_control", "parent"),
    ]:
        entry = {}
        l = results[left]
        r = results[right]
        for k, vals in l["per_unit"].items():
            if (
                k.startswith("toy24_")
                and all(x > 0 for x in r["per_unit"][k].values())
                and "cross" not in k
            ):
                RATIOS.add(k)
            if k in ["all_D", "all_P95", "all_D90"]:
                RATIOS.add(k)
            entry[k] = contrast(vals, r["per_unit"][k], k, labels)
        for j, k in enumerate(["rank", "variance"]):
            entry[k] = dict(
                candidate=l["structure"][k],
                reference=r["structure"][k],
                ratio=l["structure"][k] / r["structure"][k],
            )
            if e == 5:
                entry[k]["ratio95"] = np.quantile(
                    spectrum(left)[:, j] / spectrum(right)[:, j], [0.025, 0.975]
                ).tolist()
        # Paired readout interaction, preserving the same families in all four means.
        ordered = sorted(l["per_unit"]["D"])
        v = np.array(
            [
                [d["per_unit"][k][obj] for d in [l, r] for k in ["D", "all_D"]]
                for obj in ordered
            ]
        )
        sel = np.random.default_rng(0).integers(0, len(v), (10000, len(v)))

        def interaction(x):
            return 100 * (x[..., 1] / x[..., 3] - x[..., 0] / x[..., 2])

        entry["pooling_gap_pp"] = dict(
            point=interaction(v.mean(0)),
            ci=np.quantile(interaction(v[sel].mean(1)), [0.025, 0.975]).tolist(),
        )
        effects[left + "-" + right] = entry
    write(OUT / f"paired_effects_{e}.json", effects)
    draw(e)
    v = effects["vsr-frozen"]
    p = effects["vsr-parent"]
    g = effects["vsr-geometry_control"]

    def geom(k, target):
        return v[k]["ratio"] <= target and v[k]["ratio95"][1] < 1

    short = ["D", "toy24_raw_D5", "toy24_jpeg_D5"]
    regular = ["E", "J", "toy_E", "toy_J"] + [
        f"toy24_{fmt}_{k}{h}"
        for fmt in ["raw", "jpeg"]
        for k in ["E", "J"]
        for h in [5, 15]
    ]
    checks = {k: geom(k, 0.95 if k in short else 0.9) for k in short + regular}
    checks.update(
        core_frozen=v["map"]["delta"] >= 0.005 and v["map"]["delta95"][0] > 0,
        core_parent=p["map"]["delta95"][0] > -0.002,
        routing=g["map"]["delta"] >= 0.005 and g["map"]["delta95"][0] > 0,
        P95=v["P95"]["ratio"] <= 1 and v["P95"]["upper95_one_sided"] <= 1.02,
        structure=min(v[k]["ratio"] for k in ["rank", "variance"]) >= 0.9
        and 0.9 <= v["D90"]["ratio"] <= 1.1,
        function=min(v[k]["delta95"][0] for k in ["object", "category"]) > -0.01
        and v["pose"]["delta95"][1] <= 0.5,
        coverage=results["vsr"]["structure"]["missing"] == 0
        and all(
            max(vals.values()) == 0
            for k, vals in results["vsr"]["per_unit"].items()
            if "missing" in k
        ),
    )
    passed = all(checks.values())
    write(OUT / f"criteria_{e}.json", checks)
    if e != 5:
        return
    write(OUT / "paired_effects.json", effects)
    write(
        OUT / "metrics_by_scale_and_renderer.json",
        {
            name: {k: s for k, s in res["per_unit"].items() if k.startswith("toy24_")}
            for name, res in results.items()
        },
    )
    lines = [
        "# VSR v3 두 군 개발 평가",
        "",
        f"공통 Geometry Control parent에서 seed 0으로 군당 29,185회 추가 업데이트했다. 사전 기준 전체의 개발 판정은 {'충족' if passed else '미충족'}이다.",
        "",
        f"CORe50 mAP의 VSR−대조군 차이는 {100 * g['map']['delta']:+.3f}%p, paired 95% 구간은 [{100 * g['map']['delta95'][0]:+.3f}, {100 * g['map']['delta95'][1]:+.3f}]%p였다. 사전 실질 기준은 +0.50%p와 구간 하한 > 0이다. 이번에 실행한 routing 우월성 주 비교는 하나다.",
        "",
        "| 지표 | Frozen | 공통 parent | Geometry Control v3 | VSR v3 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in [
        "map",
        "object",
        "category",
        "pose",
        "D",
        "all_D",
        "P95",
        "D90",
        "E",
        "J",
        "rank",
        "variance",
        "toy_map",
        "toy_D",
        "toy_E",
        "toy_J",
        *short[1:],
        *regular[4:],
    ]:
        lines.append(
            "| "
            + " | ".join(
                [
                    k,
                    *[
                        f"{x:.5f}"
                        for x in [
                            v[k]["reference"],
                            p[k]["reference"],
                            g[k]["reference"],
                            v[k]["candidate"],
                        ]
                    ],
                ]
            )
            + " |"
        )
    h = read(OUT / "paired_effects_3.json")
    lines += [
        "",
        "## 학습 곡선",
        "",
        "| 군 | epoch | 평균 총손실 | C | 가중 D | 가중 E | 가중 J | clip 전 norm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        rr = history(arm)
        for ep in range(1, 6):
            sub = [r for r in rr if ep - 1 < r["epoch"] <= ep]
            vals = [
                np.average([r[k] for r in sub], weights=[r["window"] for r in sub])
                for k in [
                    "loss",
                    "C",
                    "D_weighted",
                    "E_weighted",
                    "J_weighted",
                    "gradient_norm",
                ]
            ]
            lines.append(
                "| " + " | ".join([arm, str(ep), *[f"{x:.4f}" for x in vals]]) + " |"
            )
    lines += [
        "",
        f"epoch 3→5의 주 비교 mAP 차이는 {100 * h['vsr-geometry_control']['map']['delta']:+.3f} → {100 * g['map']['delta']:+.3f}%p였다.",
        f"VSR의 ABO valid/all 상대 거리 변화는 {(v['D']['ratio'] - 1) * 100:+.2f}%와 {(v['all_D']['ratio'] - 1) * 100:+.2f}%였다. 두 집계의 효과 차이는 {v['pooling_gap_pp']['point']:.2f}%p (95% {v['pooling_gap_pp']['ci']})다.",
        "",
        "## 기준별 판정",
        "",
        *[
            "- " + k + " — " + ("충족" if val else "미충족")
            for k, val in checks.items()
        ],
        "",
        "기존 v2 VSR은 Frozen 대비 ABO valid D −8.80%, 열린 Toybox D +28.84%, CORe50 mAP에서 v2 Geometry Control 대비 +0.152%p였다. v3 두 군의 비교는 동일 parent에서의 adaptation에 한정된다. 새 renderer·시간 척도·창별 hinge 각각의 인과 기여는 이 비교로 분리되지 않는다. Magnitude·기존 recipe 연장·추가 seed·독립 영상 일반화는 미측정이다. 보호 데이터와 v2 C 판정은 보존했다.",
        "",
    ]
    ledger = [
        json.loads(x) for x in (OUT / "time_ledger.jsonl").read_text().splitlines()
    ]
    for kind in ["train", "evaluate", "validation"]:
        secs = sum(r.get("duration", 0) for r in ledger if r.get("kind") == kind)
        lines.append(f"- {kind} 두 GPU 병렬 경과시간 {secs / 60:.2f}분")
    budget = read(OUT / "budget_lock.json")
    lines.append(
        f"- 기존 실험·진단과 이번 준비 이후 경과시간의 보수적 합산 {(budget['prior_seconds'] + time.time() - budget['start']) / 3600:.3f}시간"
    )
    (OUT / "final_report_KO.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
