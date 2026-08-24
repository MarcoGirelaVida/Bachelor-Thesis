"""
make_metric_schematic.py
========================
Definitional figure for the Methodology chapter: what AUSE and ECE actually
*measure*, drawn as areas. Idealised curves on purpose — the real ones (on the
test set) are the Chapter 4 result figures; this one exists so the reader can
see the geometry behind Equations (AUSE) and (ECE).

  bin/pixi run python scripts/analysis/uncertainty/make_metric_schematic.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAVY = "#2E5AAC"
BROWN = "#C86625"
GRAY = "#8a8a8a"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 10, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

OUT = Path(__file__).resolve().parents[3] / "thesis-latex/latex/figure/Chapter3"


def panel_ause(ax):
    """Error retention: eps(t) for oracle / signal / random, AUSE = the gap."""
    prev = 0.18                       # exaggerated prevalence, for legibility
    t = np.linspace(0, 1, 400)

    # oracle removes the true errors first: all of them are gone by t = prev
    orc = np.clip((prev - t) / np.maximum(1 - t, 1e-9), 0, None)
    rnd = np.full_like(t, prev)
    # a good-but-not-perfect ranking: removes errors fast at first, then saturates
    sig = prev * np.exp(-3.2 * t) * (1 - 0.55 * np.tanh(4 * t)) + 0.004 * (1 - t)

    ax.fill_between(t, orc, rnd, color=GRAY, alpha=0.14, lw=0,
                    label="normaliser (random $-$ oracle)")
    ax.fill_between(t, orc, sig, color=NAVY, alpha=0.30, lw=0, label="AUSE")
    ax.plot(t, rnd, ":", color=GRAY, lw=1.4, label=r"random  $\varepsilon=\pi$")
    ax.plot(t, sig, "-", color=NAVY, lw=1.8, label=r"signal  $\varepsilon(t)$")
    ax.plot(t, orc, "--", color="black", lw=1.4, label=r"oracle  $\varepsilon_{orc}(t)$")

    ax.set_xlabel(r"fraction of most-uncertain voxels removed, $t$")
    ax.set_ylabel(r"error rate among retained voxels, $\varepsilon$")
    ax.set_xlim(0, 1); ax.set_ylim(0, prev * 1.18)
    ax.set_title("(a) sparsification $\\rightarrow$ AUSE", fontsize=10.5)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.95)


def panel_ece(ax):
    """Reliability diagram: ECE = the |acc - conf| gaps, weighted by bin mass."""
    conf = np.linspace(1 / 15 / 2, 1 - 1 / 15 / 2, 15)
    acc = np.clip(conf - 0.11 * np.sin(np.pi * conf) - 0.02, 0, 1)   # overconfident
    w = np.exp(3.0 * conf); w /= w.sum()                             # mass at high conf

    ax.plot([0, 1], [0, 1], "--", color="black", lw=1.2, label="perfect calibration")
    ax.bar(conf, acc, width=1 / 15 * 0.92, color=NAVY, alpha=0.75, lw=0,
           label="accuracy per bin")
    ax.bar(conf, conf - acc, bottom=acc, width=1 / 15 * 0.92, color=BROWN,
           alpha=0.45, lw=0, hatch="///", edgecolor=BROWN,
           label=r"gap $|\mathrm{acc}-\mathrm{conf}|$")

    ax2 = ax.twinx()
    ax2.plot(conf, w, "-", color=GRAY, lw=1.2, marker="o", ms=2.5)
    ax2.set_ylabel(r"bin mass $|B_m|/N$", color=GRAY, fontsize=9)
    ax2.tick_params(axis="y", colors=GRAY, labelsize=8)
    ax2.grid(False); ax2.set_ylim(0, w.max() * 3.2)

    ece = float((w * np.abs(acc - conf)).sum())
    ax.text(0.035, 0.945,
            "ECE = mass-weighted mean gap "
            f"$= {ece:.3f}$", transform=ax.transAxes, fontsize=8.5, color=BROWN)
    ax.set_xlabel(r"predicted confidence $\max_c \bar p_c$")
    ax.set_ylabel("empirical accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("(b) reliability diagram $\\rightarrow$ ECE", fontsize=10.5)
    ax.legend(fontsize=7.6, loc="upper left", bbox_to_anchor=(0.02, 0.90),
              framealpha=0.95)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    panel_ause(axes[0])
    panel_ece(axes[1])
    fig.tight_layout()
    p = OUT / "uq_metric_definitions.png"
    fig.savefig(p)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
