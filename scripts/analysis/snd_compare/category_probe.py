"""Same ABO split, same logistic probe. Encoders stay frozen.

The probe does not replace the prototype score. It asks whether the category
drop survives a linear readout of the same pooled vectors, and of the same
views before they are averaged.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "outputs/smoothie_analysis/selective_seed0/dev_lock.json"
CACHE = Path("/dev/shm/smoothie_surface_v1/crop/seed0_dev_cache")
OUT = ROOT / "outputs/smoothie_analysis/snd_compare/category_probe.json"
NAMES = ("frozen", "snd", "snd_noblend")


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def macro(flags, labels):
    buckets = defaultdict(list)
    for label, flag in zip(labels, flags):
        buckets[str(label)].append(float(flag))
    per = {k: float(np.mean(v)) for k, v in buckets.items()}
    return float(np.mean(list(per.values()))), per


def prototype(z, lock):
    fit_labels = np.array(lock["fit_labels"])
    means = unit(np.stack([z[idx].mean(0) for idx in lock["fit_indices"]]))
    cats = np.unique(fit_labels)
    proto = unit(np.stack([means[fit_labels == c].mean(0) for c in cats]))
    eval_labels = [row["product_type"] for row in lock["cat"]]
    flags = []
    for idx, label in zip(lock["cat_indices"], eval_labels):
        score = (z[idx] @ proto.T).mean(0)
        flags.append(cats[int(score.argmax())] == label)
    return macro(flags, eval_labels)


def probe():
    return LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, random_state=0
    )


def family_probe(z, lock):
    fit_labels = np.array(lock["fit_labels"])
    means = unit(np.stack([z[idx].mean(0) for idx in lock["fit_indices"]]))
    model = probe()
    model.fit(means, fit_labels)
    eval_labels = [row["product_type"] for row in lock["cat"]]
    queries = unit(np.stack([z[idx].mean(0) for idx in lock["cat_indices"]]))
    pred = model.predict(queries)
    point, per = macro(pred == np.array(eval_labels), eval_labels)
    return dict(category_balanced=point, per_category=per, iterations=int(model.n_iter_.max()))


def view_probe(z, lock):
    fit_x = np.concatenate([z[idx] for idx in lock["fit_indices"]])
    fit_y = np.concatenate([np.full(len(idx), lab) for idx, lab in zip(lock["fit_indices"], lock["fit_labels"])])
    model = probe()
    model.fit(fit_x, fit_y)
    eval_labels = [row["product_type"] for row in lock["cat"]]
    family_flags = []
    view_flags = []
    view_labels = []
    for idx, label in zip(lock["cat_indices"], eval_labels):
        prob = model.predict_proba(z[idx])
        classes = model.classes_
        family_flags.append(classes[int(prob.mean(0).argmax())] == label)
        view_flags.extend(classes[prob.argmax(1)] == label)
        view_labels.extend([label] * len(idx))
    family, family_per = macro(family_flags, eval_labels)
    views, view_per = macro(view_flags, view_labels)
    return dict(
        family_category_balanced=family,
        family_per_category=family_per,
        view_category_balanced=views,
        view_per_category=view_per,
        iterations=int(model.n_iter_.max()),
        fit_rows=int(len(fit_y)),
    )


def main():
    lock = json.loads(LOCK.read_text())
    found = {}
    for name in NAMES:
        z = np.asarray(np.load(CACHE / f"{name}_pooled.npy", mmap_mode="r"), dtype=np.float64)
        proto, proto_per = prototype(z, lock)
        found[name] = dict(
            prototype_category_balanced=proto,
            prototype_per_category=proto_per,
            family_mean_probe=family_probe(z, lock),
            view_probe=view_probe(z, lock),
        )
        print(name, proto, found[name]["family_mean_probe"]["category_balanced"], found[name]["view_probe"]["family_category_balanced"], flush=True)
    published = {
        "frozen": 0.8845588235294117,
        "snd": 0.817892156862745,
        "snd_noblend": 0.817156862745098,
    }
    for name, value in published.items():
        if abs(found[name]["prototype_category_balanced"] - value) > 1e-9:
            raise RuntimeError(f"prototype moved for {name}")
    OUT.write_text(json.dumps(dict(
        split="selective_seed0/dev_lock.json fit families and 62 eval families",
        probe="LogisticRegression C=1 lbfgs max_iter=1000 tol=1e-4 random_state=0",
        role="diagnostic. A higher probe score is not a new representation result.",
        published_prototype_reproduced=published,
        models=found,
    ), indent=1))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
