"""Render round-one learning curves from completed-step records and common endpoints."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vsr_runtime import OUT, read, write


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l]


def main():
    arms = ["vsr", "geometry_control"]
    colors = ["#176c67", "#874921"]
    decision = read(OUT / "phase1_decision.json")
    end = decision["epoch"]
    epochs = sorted(e for e in (3, 4, 5) if (OUT / f"paired_effects_{e}.json").is_file())
    effects = {e: read(OUT / f"paired_effects_{e}.json") for e in epochs}
    fig, ax = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    metrics = ["loss", "C", "beta_anchor", "weighted_D", "weighted_E", "weighted_J"]
    changes = {}
    for arm, color in zip(arms, colors):
        history = rows(OUT / arm / "seed_0/history.jsonl")
        epoch = np.array([r["epoch"] for r in history])
        for axis, key in zip(ax.flat, metrics):
            values = np.array([r[key] for r in history])
            axis.plot(epoch, values, lw=1, color=color, label=arm, alpha=0.84)
            axis.set_title(key)
            axis.set_xlabel("Epoch")
            axis.grid(alpha=0.2)
        changes[arm] = {}
        for e in range(1, end + 1):
            block = [r for r in history if e - 1 < r["epoch"] <= e]
            weights = [r["window"] for r in block]
            changes[arm][e] = {
                k: float(np.average([r[k] for r in block], weights=weights))
                for k in [*metrics, "gradient_norm", "valid_fraction", "D", "E", "J"]
            }
    ax.flat[0].legend()
    fig.savefig(OUT / "loss_curves.png", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for axis, key in zip(ax.flat, ["map", "D", "E", "J", "category", "pose"]):
        for arm, color in zip(arms, colors):
            records = [effects[e][arm + "-frozen"][key] for e in epochs]
            axis.plot(
                [0, *epochs],
                [records[0]["reference"], *[r["candidate"] for r in records]],
                color=color,
                marker="o",
                label=arm,
                linestyle="--",
            )
        axis.set_title(key)
        axis.set_xlabel("Common evaluation epoch")
        axis.set_xticks([0, *epochs])
        axis.grid(alpha=0.25)
    ax.flat[0].legend()
    fig.savefig(OUT / "development_curves.png", dpi=145)
    plt.close(fig)
    ev = rows(OUT / "time_ledger.jsonl")
    elapsed = ev[-1]["utc_unix"] - read(OUT / "budget_lock.json")["start"]
    times = {}
    for row in ev:
        if row["event"] == "group_end":
            k = row["script"]
            times[k] = times.get(k, 0.0) + row["duration"]
    diagnostics = {}
    for arm in arms:
        diagnostics[arm] = {}
        for e in [0, *epochs]:
            f = OUT / arm / "seed_0" / f"diag_{e}.json"
            if not f.exists():
                continue
            d = read(f)

            def avg(k):
                vals = [r[k] for r in d if r[k] is not None]
                return float(np.mean(vals)) if vals else None

            diagnostics[arm][e] = dict(
                C_geometry_cosine=avg("C_geom"),
                anchor_geometry_cosine=avg("anchor_geom"),
                component_norms=np.mean([r["norms"] for r in d], 0).tolist(),
                neg_norm_fraction=avg("neg_after") / avg("neg_before"),
            )
    write(
        OUT / "final_metrics.json",
        dict(
            common_epoch=end,
            phase1_seconds=elapsed,
            timed_groups_seconds=times,
            preparation_and_other_seconds=elapsed - sum(times.values()),
            epoch_means=changes,
            diagnostics=diagnostics,
            endpoints=epochs,
            decision=decision,
            independent_claim=False,
            round_two_started=False,
        ),
    )
    return changes


if __name__ == "__main__":
    main()
