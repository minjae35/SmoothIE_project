"""Paired development inference and the budget-v2 A/B/C decision at a common endpoint."""

import sys
import numpy as np
from vsr_runtime import AN, OUT, read, write

TARGETS = {"D": 0.95, "E": 0.90, "J": 0.90}
RATIOS = {"D", "E", "J", "P95", "D90", "toy_D", "toy_E", "toy_J", "toy_P95"}


def contrast(left, right, metric, labels):
    assert left.keys() == right.keys()
    keys = sorted(left)
    x = np.array([left[k] for k in keys])
    y = np.array([right[k] for k in keys])
    if metric == "category":
        strata = np.array([labels[k] for k in keys])
    elif metric.startswith("toy_"):
        strata = np.array([k.split("/")[0] for k in keys])
    else:
        strata = np.zeros(len(keys))
    rng = np.random.default_rng(0)
    xrep, yrep = [], []
    xmu, ymu = [], []
    for c in np.unique(strata):
        group = np.flatnonzero(strata == c)
        draws = rng.choice(group, (10000, len(group)))
        xrep.append(x[draws].mean(1))
        yrep.append(y[draws].mean(1))
        xmu.append(x[group].mean())
        ymu.append(y[group].mean())
    xr, yr = np.mean(xrep, 0), np.mean(yrep, 0)
    a, b = np.mean(xmu), np.mean(ymu)
    res = dict(
        candidate=float(a),
        reference=float(b),
        delta=float(a - b),
        delta95=np.quantile(xr - yr, [0.025, 0.975]).tolist(),
    )
    if metric in RATIOS:
        res.update(
            ratio=float(a / b),
            ratio95=np.quantile(xr / yr, [0.025, 0.975]).tolist(),
            upper95_one_sided=float(np.quantile(xr / yr, 0.95)),
        )
    return res


def decision(e):
    arms = ["vsr", "geometry_control", "frozen"]
    epochs = [e, e, 0]
    results = {name: read(OUT / f"{name}_{k}_metrics.json") for name, k in zip(arms, epochs)}
    records = read(AN / "selective_seed0/dev_lock.json")
    labels = {r["family"]: r["product_type"] for r in records["cat"]}
    effects = {}
    for left, right in [
        ("vsr", "frozen"),
        ("vsr", "geometry_control"),
        ("geometry_control", "frozen"),
    ]:
        l, r = results[left], results[right]
        entry = {m: contrast(vec, r["per_unit"][m], m, labels) for m, vec in l["per_unit"].items()}
        for idx, m in enumerate(["rank", "variance"]):
            a, b = l["structure"][m], r["structure"][m]

            def spectrum(arm):
                return np.load(
                    OUT / f"{arm}_{0 if arm == 'frozen' else e}_spectrum.npy", mmap_mode="r"
                )[:, idx]

            entry[m] = dict(
                candidate=a,
                reference=b,
                ratio=a / b,
                ratio95=np.quantile(spectrum(left) / spectrum(right), [0.025, 0.975]).tolist(),
            )
        effects[left + "-" + right] = entry
    write(OUT / f"paired_effects_{e}.json", effects)
    v = effects["vsr-frozen"]
    diff = effects["vsr-geometry_control"]
    complete = (
        results["vsr"]["structure"]["missing"] == 0
        and max(results["vsr"]["per_unit"]["toy_missing"].values()) == 0
    )
    goals = {m: v[m]["ratio"] <= t and v[m]["ratio95"][1] < 1 for m, t in TARGETS.items()}
    structure = (
        v["rank"]["ratio"] >= 0.9
        and v["variance"]["ratio"] >= 0.9
        and 0.90 <= v["D90"]["ratio"] <= 1.10
    )
    functional = (
        all(v[k]["delta95"][0] > -0.01 for k in ("object", "category"))
        and v["pose"]["delta95"][1] <= 0.5
    )
    toy_harm = (
        any(v[k]["ratio95"][0] > 1 for k in ("toy_D", "toy_E", "toy_J"))
        or v["toy_map"]["delta95"][1] < -0.002
        or v["toy_acc"]["delta95"][1] < -0.01
        or v["toy_margin"]["delta95"][1] < 0
    )
    criteria_A = dict(
        **goals,
        coverage=complete,
        structure=structure,
        p95=v["P95"]["ratio"] <= 1 and v["P95"]["upper95_one_sided"] <= 1.02,
        functional=functional,
        core=v["map"]["delta"] >= 0.005 and v["map"]["delta95"][0] > 0,
        routing=diff["map"]["delta"] >= 0.005 and diff["map"]["delta95"][0] > 0,
        toy_preservation=not toy_harm,
    )
    gap = float(np.mean([max(v[k]["ratio"] / target - 1, 0) for k, target in TARGETS.items()]))
    clear_function_harm = (
        any(v[k]["delta95"][1] < -0.01 for k in ["object", "category"])
        or v["pose"]["delta95"][0] > 0.5
    )
    passed_A = all(criteria_A.values())
    criteria_B = None
    grade = "A" if passed_A else "C"
    if e == 5:
        prev = read(OUT / "epoch3_decision.json")
        criteria_B = dict(
            coverage=complete,
            structure=structure,
            function=all(v[k]["delta"] >= -0.01 for k in ["object", "category"])
            and v["pose"]["delta"] <= 0.5,
            core_noninferior=min(v["map"]["delta95"][0], diff["map"]["delta95"][0]) >= -0.002,
            geometry=max(v[k]["ratio"] for k in TARGETS) <= 1.05
            and min(v[k]["ratio"] for k in TARGETS) < 1,
            trend=(gap == 0 or prev["gap"] > 0 and gap <= 0.75 * prev["gap"]),
            routing=diff["map"]["delta95"][0] > 0
            or sum(diff[k]["delta95"][1] < 0 for k in TARGETS) >= 2,
            retrieval_trend=v["map"]["candidate"] - prev["core_map"] >= -0.002,
        )
        if not passed_A and all(criteria_B.values()):
            grade = "B"
    keep = bool(e == 3 and not passed_A and not clear_function_harm)
    result = dict(
        epoch=e,
        seed=0,
        grade="continue_to_5" if keep else grade,
        criteria_A=criteria_A,
        criteria_B=criteria_B,
        clear_function_harm=clear_function_harm,
        continue_phase1=keep,
        core_map=v["map"]["candidate"],
        gap=gap,
        round2_launched=False,
    )
    write(OUT / f"epoch{e}_decision.json", result)
    if not keep:
        write(OUT / "phase1_decision.json", result)
    return result


if __name__ == "__main__":
    print(decision(int(sys.argv[1])))
