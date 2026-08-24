"""
make_tumor_figures.py
=====================
Thesis-style figures for Experiment 4 (tumour-specific uncertainty), matching the
Chapter 4 look of the other UQ figures: serif fonts, navy/brown palette, no titles.
Reads the artefacts written by evaluate_tumor_uncertainty.py and emits three PNGs
into thesis-latex/latex/figure/Chapter4/.

  1. fig_exp4_tumor_auroc.png   AUROC at detecting TUMOUR error: tumour-specific vs generic
  2. fig_exp4_perclass.png      per-class AUROC, class-specific vs generic entropy
  3. fig_exp4_referral.png      tumour-only referral Dice curve

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/make_tumor_figures.py \
      --analysis_dir experiments/nnunet/uncertainty_ensemble/_analysis/<TAG>_perclass/tumor
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = PROJECT_ROOT / "thesis-latex/latex/figure/Chapter4"

# ── shared thesis style (same palette as the other Chapter 4 UQ figures) ─────────
NAVY = "#2E5AAC"
NAVY2 = "#7AA0D8"
BROWN = "#C86625"
GREEN = "#2E8B57"
GRAY = "#8a8a8a"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 11,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

CLASS_ORDER = ["pancreas", "tumor", "veins", "arteries"]
NICE = {"pancreas": "pancreas", "tumor": "tumour", "veins": "veins", "arteries": "arteries"}


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def agg(rows, key):
    v = np.array([float(r[key]) for r in rows
                  if r.get(key, "") not in ("", "nan") and np.isfinite(float(r[key]))], float)
    return (v.mean(), v.std()) if v.size else (np.nan, np.nan)


def fig_tumor_auroc(per_case, out):
    """Bar: AUROC at detecting TUMOUR error, tumour-specific vs generic signals."""
    signals = ["entropy_median", "lc_median", "binent_tumor", "epi_tumor"]
    labels = ["ensemble entropy\n(generic)", "least confidence\n(generic)",
              "binary entropy\n(tumour-specific)", "epistemic var.\n(tumour-specific)"]
    is_specific = [False, False, True, True]
    means = [agg(per_case, f"auroc_{s}")[0] for s in signals]
    stds = [agg(per_case, f"auroc_{s}")[1] for s in signals]
    # sort by mean desc, keep label/colour aligned
    order = np.argsort(means)[::-1]
    means = [means[i] for i in order]; stds = [stds[i] for i in order]
    labels = [labels[i] for i in order]; is_specific = [is_specific[i] for i in order]
    cols = [BROWN if s else NAVY for s in is_specific]

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(len(means))
    ax.bar(x, means, yerr=stds, capsize=3.5, color=cols, edgecolor="#333333",
           linewidth=0.6, width=0.62, error_kw=dict(ecolor="#555555", lw=1.0))
    for xi, m in zip(x, means):
        ax.text(xi, m + 0.006, f"{m:.3f}", ha="center", va="bottom", fontsize=9.5)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.80, 1.0)
    ax.set_ylabel("AUROC at detecting tumour error")
    ax.grid(False, axis="x")
    # legend by colour
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=NAVY, edgecolor="#333", label="generic (fg-reduced)"),
                       Patch(facecolor=BROWN, edgecolor="#333", label="tumour-specific")],
              loc="lower left", frameon=False, fontsize=9.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    print(f"[written] {out}")


def fig_perclass(per_class, out):
    """Grouped bars: class-specific vs generic entropy AUROC, per class."""
    spec, gen, errp = [], [], []
    for c in CLASS_ORDER:
        rs = [r for r in per_class if r["cls"] == c]
        spec.append(agg(rs, "auroc_classspecific")[0])
        gen.append(agg(rs, "auroc_generic")[0])
        errp.append(agg(rs, "err_prev")[0])
    x = np.arange(len(CLASS_ORDER)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    b1 = ax.bar(x - w / 2, spec, w, color=BROWN, edgecolor="#333", linewidth=0.6,
                label="class-specific (binary entropy)")
    b2 = ax.bar(x + w / 2, gen, w, color=NAVY, edgecolor="#333", linewidth=0.6,
                label="generic (ensemble entropy)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004,
                    f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{NICE[c]}\n(err {p*100:.2f}\\%)".replace("\\%", "%")
                        for c, p in zip(CLASS_ORDER, errp)], fontsize=9.5)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("AUROC at detecting that class's error")
    ax.grid(False, axis="x")
    ax.legend(loc="lower left", frameon=False, fontsize=9.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    print(f"[written] {out}")


def fig_referral(curves, out):
    z = np.load(curves)
    f = z["frac"] * 100
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(f, z["ref_oracle"], color="#222222", ls="--", lw=1.5, label="oracle")
    ax.plot(f, z["ref_generic"], color=NAVY, lw=2.2, label="generic (ensemble entropy)")
    ax.plot(f, z["ref_tumor_specific"], color=BROWN, lw=2.2,
            label="tumour-specific (binary entropy)")
    ax.plot(f, z["ref_random"], color=GRAY, ls=":", lw=1.6, label="random referral")
    ax.set_xlabel("\\% of ROI voxels corrected (most uncertain first)".replace("\\%", "%"))
    ax.set_ylabel("tumour Dice after correction")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
    print(f"[written] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis_dir", required=True,
                    help="…/_analysis/<TAG>_perclass/tumor")
    args = ap.parse_args()
    d = Path(args.analysis_dir)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    per_case = read_csv(d / "per_case_tumor.csv")
    per_class = read_csv(d / "per_class_auroc.csv")
    fig_tumor_auroc(per_case, FIG_DIR / "fig_exp4_tumor_auroc.png")
    fig_perclass(per_class, FIG_DIR / "fig_exp4_perclass.png")
    fig_referral(d / "curves.npz", FIG_DIR / "fig_exp4_referral.png")


if __name__ == "__main__":
    main()
