"""Figures for the GC_v3 / VSR_v3 downstream report (static PNG, light surface)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ARMS, OUT, ROOT, read

FIG = ROOT / "docs/reports/2026-12-05_downstream_figs"
COLOUR = {"frozen": "#257de0", "gc_v3": "#f47230", "vsr_v3": "#00b894"}
MARK = {"frozen": "o", "gc_v3": "s", "vsr_v3": "^"}
NAME = {"frozen": "Frozen DINOv2", "gc_v3": "GC_v3", "vsr_v3": "VSR_v3"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 160, "savefig.bbox": "tight", "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def retrieval():
    p = read(OUT / "retrieval_audit.json")["protocols"]
    rows = [
        ("Original (dev 72 objects)\nwithin-category gallery, 24 images", "dev72/original(within-category,both directions,full frame)", "dev72", "category", 0.266),
        ("Same protocol, independent 73 objects", "new73/pooled/gallery=category", "new73", "category", 0.266),
        ("Independent 73, all-category gallery", "new73/pooled/gallery=all", "new73", "all", None),
        ("Joint gallery of 181 objects (724 images)\nqueries: independent 73", "joint181-gallery/pooled/queries=new73 (ryplus->rxplus)", None, None, 0.014),
        ("Joint gallery, centre crop only", "joint181-gallery/centre_pooled/queries=new73 (ryplus->rxplus)", None, None, None),
        ("Joint gallery, border only (centre masked)", "joint181-gallery/border_pooled/queries=new73 (ryplus->rxplus)", None, None, None),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for i, (label, key, cohort, scope, chance) in enumerate(rows):
        y = len(rows) - 1 - i
        m = p[key]["map"]
        ax.plot([m["frozen"]["mean"], m["gc_v3"]["mean"]], [y, y], color=AXIS, lw=1.2, zorder=1)
        for a in ARMS:
            lo, hi = m[a]["ci95"]
            ax.plot([lo, hi], [y, y], color=COLOUR[a], lw=1.6, alpha=0.55, zorder=2)
            ax.scatter(m[a]["mean"], y, s=46, marker=MARK[a], color=COLOUR[a], edgecolor="white", linewidth=1.2,
                       zorder=3, label=NAME[a] if i == 0 else None)
        if cohort:
            c = p[f"{cohort}/context-only descriptors (no encoder)"]["border_colour_hist"][scope]
            ax.scatter(c, y, s=40, marker="D", color="#8a8a8a", edgecolor="white", linewidth=1.2, zorder=3,
                       label="Border colour histogram (no encoder)" if i == 0 else None)
        if chance:
            ax.plot([chance, chance], [y - 0.28, y + 0.28], color=MUTED, lw=1.2,
                    label="Chance" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("mAP (mean over query objects; bars: 95% object bootstrap interval)")
    ax.set_title("Toybox cross-clip instance retrieval under the original and stricter protocols")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=8, ncol=1)
    fig.savefig(FIG / "fig1_toybox_retrieval.png")
    plt.close(fig)


def abo():
    r = read(OUT / "abo_multiview_pooled_set.json")
    cells = r["cells"]
    m = r["readouts"]["linear"]["macro"]

    def series(pairs):
        ix = [cells.index(f"K={k},D={d}") for k, d in pairs]
        return {a: (np.array(m[a]["mean"])[ix], np.array(m[a]["lo"])[ix], np.array(m[a]["hi"])[ix]) for a in ARMS}

    panels = [
        ("Views 5° apart", "Number of views K", [1, 2, 3, 4, 6, 8, 12], [(k, 5) for k in (1, 2, 3, 4, 6, 8, 12)]),
        ("Views 30° apart", "Number of views K", [1, 2, 3, 4, 6, 8, 12], [(1, 5)] + [(k, 30) for k in (2, 3, 4, 6, 8, 12)]),
        ("Four views", "Angle between consecutive views (deg)", [5, 10, 15, 30, 45, 60, 90], [(4, d) for d in (5, 10, 15, 30, 45, 60, 90)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    for ax, (title, xlabel, xs, pairs) in zip(axes, panels):
        s = series(pairs)
        pos = np.arange(len(xs))
        for a in ARMS:
            mean, lo, hi = s[a]
            ax.fill_between(pos, lo, hi, color=COLOUR[a], alpha=0.10, linewidth=0)
            ax.plot(pos, mean, color=COLOUR[a], lw=2, marker=MARK[a], ms=5.5, mec="white", mew=1, label=NAME[a])
        ax.set_xticks(pos)
        ax.set_xticklabels(xs)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Macro accuracy (20 classes)")
    fig.suptitle("ABO multiview category recognition, linear probe with view fusion (bands: 95% interval)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(FIG / "fig2_abo_multiview.png")
    plt.close(fig)


def motion():
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), sharey=True)
    titles = {"pooled": "Patch-mean (trained readout)", "cls": "CLS token", "grid": "2x2 region grid (spatial)"}
    strides = (1, 2, 4, 6)
    xs = [f"{s / 6:.2f}" for s in strides]
    for ax, feature in zip(axes, ("pooled", "cls", "grid")):
        c = read(OUT / f"motion_{feature}_gru_sym.json")["cells"]
        pos = np.arange(len(strides))
        shuffled = np.mean([[c[f"s{s}|shuffled"]["direction"][a]["mean"] for s in strides] for a in ARMS], 0)
        ax.plot(pos, shuffled, color="#8a8a8a", lw=1.6, ls=(0, (4, 2)), marker="D", ms=4, mec="white", mew=0.8,
                label="Shuffled frame order (all encoders)")
        for a in ARMS:
            mean = [c[f"s{s}|ordered"]["direction"][a]["mean"] for s in strides]
            lo = [c[f"s{s}|ordered"]["direction"][a]["ci95"][0] for s in strides]
            hi = [c[f"s{s}|ordered"]["direction"][a]["ci95"][1] for s in strides]
            ax.fill_between(pos, lo, hi, color=COLOUR[a], alpha=0.10, linewidth=0)
            ax.plot(pos, mean, color=COLOUR[a], lw=2, marker=MARK[a], ms=5.5, mec="white", mew=1, label=NAME[a])
        ax.set_xticks(pos)
        ax.set_xticklabels(xs)
        ax.set_xlabel("Interval between frames (s), 16 frames")
        ax.set_title(titles[feature])
        ax.set_ylim(0.45, 1.0)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Rotation-direction accuracy (chance 0.5)")
    fig.suptitle("Toybox rotation direction from frozen frame features, time-symmetrised (bands: 95% interval)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="lower center", ncol=4, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(FIG / "fig3_toybox_direction.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    retrieval()
    abo()
    motion()
