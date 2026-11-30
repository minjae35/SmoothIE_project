"""Verify all one-epoch checkpoints and produce paired development readouts and curves."""

import json
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from data import OUT, STEPS, digest
from run import POINTS, write_json


def read(file):
    return json.loads(file.read_text())


def main():
    curves = {}
    training = {}
    checkpoints = {}
    labels = []
    for arm in ("C", "L", "N"):
        folder = OUT / arm
        journals = [
            entry for f in sorted(folder.glob("loss_*.json")) for entry in read(f)
        ]
        assert [r["step"] for r in journals] == list(range(1, STEPS + 1))
        assert np.isfinite(
            [
                [r[k] for k in ("rank", "keep", "L", "N", "total", "grad")]
                for r in journals
            ]
        ).all()
        files = [read(folder / f"dev_{p:05d}.json") for p in POINTS]
        curves[arm] = files
        if labels:
            assert labels == [(r["category"], r["id"]) for r in files[-1]["objects"]]
        else:
            labels = [(r["category"], r["id"]) for r in files[-1]["objects"]]
        state_path = folder / f"step_{STEPS:05}.pt"
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        assert st["step"] == STEPS and st["next_epoch"] == 1 and st["next_batch"] == 0
        assert len(st["optimizer"]["state"]) == len(st["model"]) == 16
        assert all(
            int(v["step"]) == STEPS and torch.isfinite(v["exp_avg_sq"]).all()
            for v in st["optimizer"]["state"].values()
        )
        assert st["protocol_sha256"] == digest(OUT / "protocol.json")
        assert all(r["update_norm"] > 0 for r in files[1:])
        checkpoints[arm] = {
            "sha256": digest(state_path),
            "seconds_through_last_update": st["elapsed"],
            "lambda": st["lambda_smooth"],
        }
        probes = [r for r in journals if "rank_grad" in r]
        training[arm] = dict(
            quarters=[],
            grad_probe_mean=np.mean([r["weighted_smooth_grad"] for r in probes]),
            rank_grad_probe_mean=np.mean([r["rank_grad"] for r in probes]),
            weighted_over_rank=sum(r["weighted_smooth_grad"] for r in probes)
            / sum(r["rank_grad"] for r in probes),
            num_probes=len(probes),
        )
        for lo, hi in zip(POINTS, POINTS[1:]):
            subset = journals[lo:hi]
            training[arm]["quarters"].append(
                {
                    k: np.mean([r[k] for r in subset])
                    for k in ("rank", "keep", "L", "N", "total", "grad")
                }
            )
    assert all(curves[a][0]["mean"] == curves["C"][0]["mean"] for a in ("L", "N"))
    categories = np.array([c for c, _ in labels])
    rng = np.random.default_rng(0)
    draws = np.concatenate(
        [
            rng.choice(g, (10000, len(g)))
            for c in sorted(set(categories))
            if len(g := np.where(categories == c)[0])
        ],
        axis=1,
    )
    comparisons = {}
    for other in ("C", "N", "frozen"):
        ref = curves[other][-1] if other != "frozen" else curves["C"][0]
        left = curves["L"][-1]
        diffs = {}
        for k in left["mean"]:
            a = np.array([o[k] for o in left["objects"]])
            b = np.array([o[k] for o in ref["objects"]])
            delta = a - b
            boot = delta[draws].mean(1)
            diffs[k] = dict(
                delta=delta.mean(),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                lower95=np.quantile(boot, 0.05),
                upper95=np.quantile(boot, 0.95),
                up=int((delta > 1e-9).sum()),
                down=int((delta < -1e-9).sum()),
            )
            if k == "distance":
                ratios = a[draws].mean(1) / b[draws].mean(1)
                diffs[k].update(
                    ratio=a.mean() / b.mean(),
                    ratio_ci95=np.quantile(ratios, [0.025, 0.975]).tolist(),
                )
        comparisons["L_" + other] = diffs
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, k, title in zip(
        axes.flat,
        ["map", "distance", "margin", "jerk", "angle", "rank"],
        [
            "Cross-clip retrieval mAP (%)",
            "Adjacent cosine distance",
            "Best correct − strongest wrong",
            "Log-speed jerk",
            "Turning angle (degrees)",
            "Fixed fit-panel rank loss",
        ],
    ):
        for arm, name in [
            ("C", "Identity control"),
            ("L", "Temporal local"),
            ("N", "Matched nonlocal"),
        ]:
            vals = [
                r["monitor"]["rank"]
                if k == "rank"
                else r["mean"][k] * (100 if k == "map" else 1)
                for r in curves[arm]
            ]
            ax.plot(np.array(POINTS) / STEPS, vals, "o-", label=name)
        ax.grid(alpha=0.2)
        ax.set(xlabel="Completed epoch", title=title)
    axes.flat[0].legend(fontsize=8)
    figure.savefig(OUT / "development_curves.png", dpi=170)
    res = dict(
        curves={
            a: [
                dict(
                    step=f["step"],
                    mean=f["mean"],
                    fixed_fit=f["monitor"],
                    update_norm=f["update_norm"],
                )
                for f in fs
            ]
            for a, fs in curves.items()
        },
        conditional_paired_comparisons=comparisons,
        fit=training,
        checkpoints=checkpoints,
        cumulative_weighted_grad_L_over_N=training["L"]["grad_probe_mean"]
        / training["N"]["grad_probe_mean"],
        normalized_grad_L_over_N=training["L"]["weighted_over_rank"]
        / training["N"]["weighted_over_rank"],
    )
    write_json(OUT / "results.json", res)


if __name__ == "__main__":
    main()
