"""
make_results_figures.py
=======================
Builds every figure of the "Results & Analysis" chapter that is derived from the
MLflow file store, plus prints the numbers quoted in the text so that the chapter
can be re-checked against the data at any time.

It reads only two things:
  * the MLflow file store (run params/tags/metrics), for the aggregate results;
  * the ``eval/per_case_metrics.csv`` artifact of each run, for everything that
    needs a per-case (paired) analysis.

Everything is fold-matched: a contrast between two configurations is only ever
computed over the folds both of them actually have, and the paired statistics are
computed over the 28 held-out test cases.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/make_results_figures.py
  # or, to read a different store:
  bin/pixi run python scripts/analysis/make_results_figures.py --mlruns /path/to/mlruns
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── shared thesis style (same palette as the Chapter 4 UQ figures) ──────────────
NAVY = "#2E5AAC"
NAVY2 = "#7AA0D8"
BROWN = "#C86625"
BROWN2 = "#E0A97B"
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

CLASSES = ["pancreas", "tumor", "veins", "arteries"]
NICE = {"pancreas": "pancreas", "tumor": "tumour", "veins": "veins", "arteries": "arteries"}


# ════════════════════════════════════════════════════════════════════════════════
# Loading
# ════════════════════════════════════════════════════════════════════════════════
def _read_kv_dir(d: Path, prefix: str) -> dict:
    out = {}
    if d.is_dir():
        for f in d.iterdir():
            if f.is_file():
                try:
                    out[f"{prefix}.{f.name}"] = f.read_text().strip()
                except OSError:
                    pass
    return out


def _read_metric(path: Path):
    """MLflow metric file: '<ts> <value> <step>' per line. Returns (last, series)."""
    rows = []
    for line in path.read_text().strip().split("\n"):
        parts = line.split()
        if len(parts) >= 2:
            step = int(parts[2]) if len(parts) >= 3 else len(rows)
            rows.append((step, float(parts[1])))
    if not rows:
        return None, None
    s = pd.Series(dict(rows)).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return rows[-1][1], s


def load_runs(mlruns: Path) -> pd.DataFrame:
    runs = []
    for exp in sorted(mlruns.iterdir()):
        if not exp.is_dir() or exp.name in (".trash", "models") or not (exp / "meta.yaml").exists():
            continue
        expname = next(ln.split(":", 1)[1].strip()
                       for ln in open(exp / "meta.yaml") if ln.startswith("name:"))
        for run in sorted(exp.iterdir()):
            if not run.is_dir() or not (run / "meta.yaml").exists():
                continue
            d = {"experiment": expname, "run_id": run.name, "run_dir": str(run)}
            for ln in open(run / "meta.yaml"):
                if ln.startswith(("status:", "lifecycle_stage:")):
                    k, v = ln.split(":", 1)
                    d[k] = v.strip()
            d.update(_read_kv_dir(run / "params", "p"))
            d.update(_read_kv_dir(run / "tags", "t"))
            mdir = run / "metrics"
            if mdir.is_dir():
                for f in mdir.iterdir():
                    if f.is_file():
                        last, _ = _read_metric(f)
                        if last is not None:
                            d[f"m.{f.name}"] = last
            csvp = run / "artifacts" / "eval" / "per_case_metrics.csv"
            d["percase_csv"] = str(csvp) if csvp.exists() else None
            runs.append(d)
    R = pd.DataFrame(runs)
    R["name"] = R["t.mlflow.runName"]
    R["ds"] = R.experiment.str.extract(r"Dataset(\d\d\d)")[0]
    for c in R.columns:
        if c.startswith("m."):
            R[c] = pd.to_numeric(R[c], errors="coerce")
    return R


def load_per_case(R: pd.DataFrame, splits_json: Path) -> pd.DataFrame:
    """Long per-case table; the 'train' subset is split into trainval / trainfit."""
    kf = json.load(open(splits_json)) if splits_json.exists() else {}
    frames = []
    for _, r in R.iterrows():
        if not r["percase_csv"]:
            continue
        c = pd.read_csv(r["percase_csv"])
        c["run_id"] = r["run_id"]
        c["name"] = r["name"]
        c["ds"] = r["ds"]
        fold = r.get("t.fold")
        c["fold"] = fold
        if fold in kf:
            val = set(kf[fold]["val"])
            istrain = c.subset == "train"
            c.loc[istrain & c.case_id.isin(val), "subset"] = "trainval"
            c.loc[c.subset == "train", "subset"] = "trainfit"
        frames.append(c)
    return pd.concat(frames, ignore_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════════
MED = "nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres__fold%d"
ISO = "nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres__fold%d"
ISO6 = "nnUNetTrainer1e3_250e__ResEncLISO6__3d_fullres__fold%d"
MEDM = "nnUNetTrainer1e3_250e__ResEncMMedian__3d_fullres__fold%d"
SCRM = "nnUNetTrainer__ResEncMMedian__3d_fullres__fold%d"
MEDL_SCR = "nnUNetTrainer__ResEncLMedian__3d_fullres__fold%d"
DA5 = "nnUNetTrainer1e3_250e_DA5__ResEncLMedian__3d_fullres__fold%d"
DA5O = "nnUNetTrainer1e3_250e_DA5ord0__ResEncLMedian__3d_fullres__fold%d"
DA5S = "nnUNetTrainer1e3_250e_DA5Segord0__ResEncLMedian__3d_fullres__fold%d"
WUMED = "nnUNetTrainer1e3_250e_polylrlin__ResEncLMedian__3d_fullres__fold%d"
WUMEDDA5 = "nnUNetTrainer1e3_250e_DA5_polylrlin__ResEncLMedian__3d_fullres__fold%d"
WUISO = "nnUNetTrainer1e3_250e_polylrlin__ResEncLISO__3d_fullres__fold%d"
ISODA5 = "nnUNetTrainer1e3_250e_DA5__ResEncLISO__3d_fullres__fold%d"
ISODA5WU = "nnUNetTrainer1e3_250e_DA5_polylrlin__ResEncLISO__3d_fullres__fold%d"
W3MED = "nnUNetTrainer1e3_250e_tumorFgW3__ResEncLMedian__3d_fullres__fold%d"
W3ISO = "nnUNetTrainer1e3_250e_DA5_polylrlin_tumorFgW3__ResEncLISO__3d_fullres__fold%d"
TOPK = "nnUNetTrainer1e3_250e_DA5_polylrlin_DiceTopK10__ResEncLISO__3d_fullres__fold%d"
FTV = "nnUNetTrainer1e3_250e_DA5_polylrlin_FocalTversky__ResEncLISO__3d_fullres__fold%d"
# Inference-variant arms of the selected model (fresh MLflow runs, see
# config/final_eval/ds4_final_ft_* and config/tta_ablation/ds4_nott_ft_*).
MEDFIN = "nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres__fold%d__final"
MEDNOTT = "nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres__fold%d__nott"


def arm(P, pat, folds, subset="test", cls="tumor", metric="dice"):
    """Per-case value of one configuration, averaged over the folds available."""
    cols = []
    for f in folds:
        s = P[(P.name == (pat % f)) & (P.subset == subset) & (P.class_name == cls)]
        if len(s):
            cols.append(s.set_index("case_id")[metric])
    if not cols:
        return None
    return pd.concat(cols, axis=1).mean(axis=1)


def paired(P, a_pat, b_pat, folds_a, folds_b, cls="tumor", metric="dice"):
    """Fold-matched, case-paired difference a-b. Returns (A, B, common folds)."""
    common = sorted(set(folds_a) & set(folds_b))
    A = arm(P, a_pat, common, cls=cls, metric=metric)
    B = arm(P, b_pat, common, cls=cls, metric=metric)
    if A is None or B is None:
        return None, None, common
    idx = A.index.intersection(B.index)
    return A[idx], B[idx], common


def folds_of(P, pat, upto=4):
    return [f for f in range(upto) if (pat % f) in set(P.name)]


def ci95(d):
    """Normal-approximation 95% CI of the mean of the paired differences."""
    d = np.asarray(d, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - 1.96 * se, d.mean() + 1.96 * se


def wilcoxon_p(a, b):
    try:
        from scipy import stats
        return stats.wilcoxon(a, b).pvalue
    except Exception:
        return np.nan


# ════════════════════════════════════════════════════════════════════════════════
# Figure 1 — ablation forest plot
# ════════════════════════════════════════════════════════════════════════════════
def fig_forest(P, figdir):
    """Every fold-matched contrast, as a paired effect on tumour Dice (28 test cases)."""
    C = [
        ("Pretraining (ResEnc-M, 250e vs 1000e scratch)", MEDM, SCRM, "init"),
        ("ResEnc-L vs ResEnc-M (median)",                 MED, MEDM, "arch"),
        ("6-stage vs 7-stage plan (both 1 mm iso)",       ISO6, ISO, "plan"),
        ("Median vs isotropic spacing (7-stage iso)",     MED, ISO, "plan"),
        ("Median vs isotropic spacing (both 6-stage)",    MED, ISO6, "plan"),
        ("Warm-up, isotropic 7-stage plan",               ISODA5WU, ISO, "sched"),
        ("Warm-up, median plan",                          WUMED, MED, "sched"),
        ("DA5 vs default augmentation (median)",          DA5, MED, "aug"),
        ("DA5Segord0 vs default augmentation (median)",   DA5S, MED, "aug"),
        ("DA5ord0 vs default augmentation (median)",      DA5O, MED, "aug"),
        ("Tumour oversampling $\\times$3 (median)",       W3MED, MED, "sampl"),
        ("Tumour oversampling $\\times$3 (isotropic)",    W3ISO, ISODA5WU, "sampl"),
        ("Dice+TopK10 vs Dice+CE",                        TOPK, ISODA5WU, "loss"),
        ("Focal Tversky vs Dice+CE",                      FTV, ISODA5WU, "loss"),
    ]
    COLOR = {"init": NAVY, "arch": NAVY, "plan": BROWN, "sched": GREEN,
             "aug": GRAY, "sampl": "#8e6bb5", "loss": "#b5456b"}
    rows = []
    for lab, a, b, fam in C:
        fa, fb = folds_of(P, a), folds_of(P, b)
        A, B, common = paired(P, a, b, fa, fb)
        if A is None or not len(common):
            continue
        d = (A - B).values
        lo, hi = ci95(d)
        rows.append(dict(label=lab, fam=fam, delta=d.mean(), lo=lo, hi=hi,
                         p=wilcoxon_p(A.values, B.values), k=len(common),
                         wins=int((d > 0).sum()), n=len(d)))
    D = pd.DataFrame(rows).sort_values("delta")

    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    ax.axvline(0, color="#444444", lw=1.0, zorder=1)
    for i, (_, r) in enumerate(D.iterrows()):
        c = COLOR[r.fam]
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2.0, alpha=.55,
                solid_capstyle="round", zorder=2)
        sig = r.p < 0.05
        ax.plot(r.delta, i, "o", ms=8 if sig else 6.5, color=c if sig else "white",
                mec=c, mew=1.6, zorder=3)
    ax.set_yticks(np.arange(len(D)))
    ax.set_yticklabels(D.label, fontsize=9.5)
    ax.set_xlabel("Change in tumour Dice on the 28 test cases  (paired, fold-matched)")
    ax.set_ylim(-0.7, len(D) - 0.3)
    for i, (_, r) in enumerate(D.iterrows()):
        star = "*" if r.p < 0.05 else ""
        ax.text(0.995, i, f"{r.delta:+.3f}{star}   {r.wins}/{r.n}   $k$={r.k}",
                transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8.2, color="#333333")
    ax.set_xlim(-0.17, 0.21)
    ax.grid(axis="y", visible=False)
    leg = [Line2D([], [], marker="o", ls="", color=NAVY, mec=NAVY, label="significant ($p<0.05$)"),
           Line2D([], [], marker="o", ls="", color="white", mec=GRAY, mew=1.6,
                  label="not significant")]
    ax.legend(handles=leg, loc="upper left", fontsize=8.5, framealpha=.95)
    fig.savefig(figdir / "fig_ablation_forest.png")
    plt.close(fig)
    print("\n=== FIG 1 forest (delta tumour Dice, paired over 28 test cases) ===")
    print(D[["label", "k", "delta", "lo", "hi", "p", "wins", "n"]].round(4).to_string(index=False))
    return D


# ════════════════════════════════════════════════════════════════════════════════
# Figure 2 — the stage-count confound
# ════════════════════════════════════════════════════════════════════════════════
def fig_stages(P, figdir):
    folds = [0, 1]
    D = pd.DataFrame({"Median\n6 stages": arm(P, MED, folds),
                      "1 mm iso\n6 stages": arm(P, ISO6, folds),
                      "1 mm iso\n7 stages": arm(P, ISO, folds)})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3),
                             gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    m, sd = D.mean(), D.std()
    ax.bar(range(3), m, color=[NAVY, GREEN, BROWN], alpha=.75, width=.62,
           edgecolor="#333333", lw=.7)
    ax.errorbar(range(3), m, yerr=sd / np.sqrt(len(D)), fmt="none",
                ecolor="#333333", capsize=4, lw=1.1)
    err = sd / np.sqrt(len(D))
    for i, v in enumerate(m):
        ax.text(i, v + err.iloc[i] + .020, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(D.columns, fontsize=9.5)
    ax.set_ylabel("Tumour Dice (test)"); ax.set_ylim(0, .75)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    for case in D.index:
        ax.plot([0, 1, 2], D.loc[case], color=GRAY, lw=.7, alpha=.55, marker="o", ms=2.6)
    ax.plot([0, 1, 2], m, color=NAVY, lw=2.4, marker="o", ms=7, zorder=5, label="mean")
    ax.set_xticks(range(3)); ax.set_xticklabels(D.columns, fontsize=9.5)
    ax.set_ylabel("Tumour Dice (test)"); ax.set_xlim(-.35, 2.35)
    ax.legend(fontsize=9); ax.grid(axis="x", visible=False)
    fig.savefig(figdir / "fig_stage_mismatch.png")
    plt.close(fig)
    print("\n=== FIG 2 stage mismatch (folds 0-1) ===")
    print(D.mean().round(4).to_string())
    for a, b in [("1 mm iso\n6 stages", "1 mm iso\n7 stages"),
                 ("Median\n6 stages", "1 mm iso\n6 stages")]:
        print(f"  {a!r} - {b!r}: delta={D[a].mean()-D[b].mean():+.4f}  p={wilcoxon_p(D[a], D[b]):.4f}")
    return D


# ════════════════════════════════════════════════════════════════════════════════
# Figure 3 — warm-up x plan interaction
# ════════════════════════════════════════════════════════════════════════════════
def fig_warmup(P, figdir):
    cells = [("median plan, default DA", MED, WUMED, NAVY, "-"),
             ("median plan, DA5", DA5, WUMEDDA5, NAVY, "--"),
             ("isotropic 7-stage plan, default DA", ISO, WUISO, BROWN, "-"),
             ("isotropic 7-stage plan, DA5", ISODA5, ISODA5WU, BROWN, "--")]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    out = []
    for lab, poly, wu, c, ls in cells:
        A, B, common = paired(P, poly, wu, folds_of(P, poly), folds_of(P, wu))
        if A is None or not len(common):
            continue
        ax.plot([0, 1], [A.mean(), B.mean()], color=c, ls=ls, lw=2.0,
                marker="o", ms=7, label=f"{lab}  ($k$={len(common)})")
        out.append((lab, A.mean(), B.mean(), B.mean() - A.mean(),
                    wilcoxon_p(B.values, A.values), len(common)))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["PolyLR", "PolyLR + 50-epoch\nlinear warm-up"])
    ax.set_xlim(-.32, 1.32)
    ax.set_ylabel("Tumour Dice (test)")
    ax.legend(fontsize=8.6, loc="lower left", framealpha=.95)
    ax.grid(axis="x", visible=False)
    fig.savefig(figdir / "fig_warmup_interaction.png")
    plt.close(fig)
    print("\n=== FIG 3 warm-up interaction ===")
    for o in out:
        print(f"  {o[0]:<38} poly={o[1]:.4f} warmup={o[2]:.4f} d={o[3]:+.4f} p={o[4]:.4f} k={o[5]}")
    return out


# ════════════════════════════════════════════════════════════════════════════════
# Figure 4 — validation vs test
# ════════════════════════════════════════════════════════════════════════════════
def fig_val_test(R, P, figdir):
    from scipy import stats
    d = P[(P.ds == "004") & (~P.name.str.endswith("__final")) &
          (P.subset.isin(["trainval", "test"]))]
    piv = d.pivot_table(index="name", columns=["subset", "class_name"], values="dice")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    x = piv[("trainval", "tumor")]; y = piv[("test", "tumor")]
    ok = x.notna() & y.notna()
    ax.plot([.3, .8], [.3, .8], color=GRAY, ls="--", lw=1.0, zorder=1)
    ax.scatter(x[ok], y[ok], s=34, color=NAVY, alpha=.65, edgecolor="white", lw=.6, zorder=3)
    r = stats.pearsonr(x[ok], y[ok])[0]; rho = stats.spearmanr(x[ok], y[ok])[0]
    ax.set_xlabel("Tumour Dice, own-fold validation (22 cases)")
    ax.set_ylabel("Tumour Dice, held-out test (28 cases)")
    ax.text(.03, .95, f"$n$ = {int(ok.sum())} configurations\n$r$ = {r:.2f},  $\\rho$ = {rho:.2f}\n"
                      f"mean gap = {(y[ok]-x[ok]).mean():+.3f}",
            transform=ax.transAxes, va="top", fontsize=9.5,
            bbox=dict(fc="white", ec="#cccccc", boxstyle="round,pad=0.4"))
    ax.set_xlim(.44, .78); ax.set_ylim(.36, .70)

    ax = axes[1]
    gaps = [(piv[("test", c)] - piv[("trainval", c)]).dropna() for c in CLASSES]
    bp = ax.boxplot(gaps, patch_artist=True, widths=.55,
                    medianprops=dict(color="#333333", lw=1.4),
                    flierprops=dict(marker="o", ms=3, mfc=GRAY, mec="none", alpha=.6))
    for b, c in zip(bp["boxes"], [NAVY2, BROWN, NAVY2, NAVY2]):
        b.set(facecolor=c, alpha=.6, edgecolor="#333333", lw=.8)
    ax.axhline(0, color="#444444", lw=1.0)
    ax.set_xticklabels([NICE[c] for c in CLASSES])
    ax.set_ylabel("Dice gap  (test $-$ validation)")
    ax.grid(axis="x", visible=False)
    fig.savefig(figdir / "fig_val_test_gap.png")
    plt.close(fig)
    print("\n=== FIG 4 validation vs test ===")
    print(f"  n configurations = {int(ok.sum())}, pearson r={r:.3f}, spearman rho={rho:.3f}")
    for c in CLASSES:
        g = (piv[("test", c)] - piv[("trainval", c)]).dropna()
        print(f"  {c:<9} test={piv[('test',c)].mean():.4f} val={piv[('trainval',c)].mean():.4f} "
              f"gap={g.mean():+.4f} (sd {g.std():.4f})")
    return piv


# ════════════════════════════════════════════════════════════════════════════════
# Figure 5 — the case is the unit of variation
# ════════════════════════════════════════════════════════════════════════════════
def fig_case_profile(P, figdir):
    """Tumour Dice of every test case under every fine-tuned DS004 configuration."""
    d = P[(P.ds == "004") & (P.subset == "test") & (P.class_name == "tumor") &
          P.name.str.contains("1e3_250e") & (~P.name.str.endswith("__final"))]
    M = d.pivot_table(index="case_id", columns="name", values="dice")
    order = M.mean(axis=1).sort_values().index
    M = M.loc[order]

    fig, axes = plt.subplots(2, 1, figsize=(11.4, 7.4),
                             gridspec_kw={"height_ratios": [1, 1.25]}, sharex=True)
    ax = axes[0]
    for j, case in enumerate(M.index):
        v = M.loc[case].dropna()
        ax.scatter(np.full(len(v), j) + np.random.uniform(-.16, .16, len(v)), v,
                   s=8, color=NAVY, alpha=.30, edgecolor="none", zorder=2)
    ax.plot(range(len(M)), M.mean(axis=1), color=BROWN, lw=1.8, marker="o", ms=4,
            zorder=4, label="mean over configurations")
    ax.axhline(M.values[~np.isnan(M.values)].mean(), color=GRAY, ls="--", lw=1.0,
               label="grand mean")
    ax.set_ylabel("Tumour Dice (test)")
    ax.set_ylim(-.03, 1.0)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    im = ax.imshow(M.T.values, aspect="auto", cmap="RdYlBu", vmin=0, vmax=.95,
                   interpolation="nearest")
    ax.set_yticks([]); ax.set_ylabel(f"{M.shape[1]} fine-tuned configurations")
    ax.set_xticks(range(len(M)))
    ax.set_xticklabels([c.replace("rtum", "") for c in M.index], fontsize=7.5, rotation=90)
    ax.set_xlabel("Test case (sorted by mean tumour Dice)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=.012, fraction=.03)
    cb.set_label("tumour Dice", fontsize=9)
    fig.savefig(figdir / "fig_case_profile.png")
    plt.close(fig)

    within = M.std(axis=1).mean()          # spread across configurations, within a case
    between = M.mean(axis=1).std()         # spread across cases
    print("\n=== FIG 5 case profile ===")
    print(f"  {M.shape[1]} configurations x {M.shape[0]} test cases")
    print(f"  mean SD across configurations, within a case : {within:.4f}")
    print(f"  SD across cases of the per-case mean          : {between:.4f}")
    print(f"  ratio (between / within)                      : {between/within:.2f}")
    var_case = M.mean(axis=1).var()
    var_cfg = M.mean(axis=0).var()
    print(f"  variance of per-case means   = {var_case:.5f}")
    print(f"  variance of per-config means = {var_cfg:.5f}   ratio = {var_case/var_cfg:.1f}x")
    print("  worst 5 cases:", list(M.index[:5]))
    print("  best 5 cases :", list(M.index[-5:]))
    return M


# ════════════════════════════════════════════════════════════════════════════════
# Figure 6 — false-positive islands and the boundary metrics
# ════════════════════════════════════════════════════════════════════════════════
def fig_fp_islands(P, figdir):
    sel = {
        "ResEnc-M, from scratch": SCRM,
        "ResEnc-L, 7-stage iso plan": ISO,
        "ResEnc-L, median plan": MED,
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    cols = [BROWN, GREEN, NAVY]
    rows = []
    for i, ((lab, pat), c) in enumerate(zip(sel.items(), cols)):
        v = arm(P, pat, folds_of(P, pat), metric="masd").dropna()
        v = v.clip(lower=.05)
        ax.scatter(v, np.full(len(v), i) + np.random.uniform(-.13, .13, len(v)),
                   s=26, color=c, alpha=.6, edgecolor="white", lw=.5)
        ax.plot(v.median(), i, "|", ms=22, color="#222222", mew=2.2, zorder=5)
        ax.plot(v.mean(), i, "v", ms=8, color="#222222", zorder=5)
        rows.append((lab, v.mean(), v.median(), v.max(), int((v > 20).sum()),
                     v.sort_values().iloc[:-1].mean()))
    ax.set_xscale("log")
    ax.set_yticks(range(len(sel))); ax.set_yticklabels(list(sel), fontsize=9.5)
    ax.set_xlabel("Tumour MASD per test case (mm, log scale)")
    ax.axvline(20, color=GRAY, ls=":", lw=1.0)
    ax.text(21, -.42, "20 mm", color=GRAY, fontsize=8.5)
    ax.set_ylim(-.6, len(sel) - .4)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], marker="|", ls="", color="#222222", mew=2.2, ms=14,
                              label="median"),
                       Line2D([], [], marker="v", ls="", color="#222222", ms=7, label="mean")],
              fontsize=8.5, loc="lower right")

    ax = axes[1]
    dic = arm(P, MED, folds_of(P, MED))
    msd = arm(P, MED, folds_of(P, MED), metric="masd")
    idx = dic.index.intersection(msd.index)
    ax.scatter(dic[idx], msd[idx].clip(lower=.05), s=34, color=NAVY, alpha=.7,
               edgecolor="white", lw=.6)
    ax.set_yscale("log")
    ax.set_xlabel("Tumour Dice (test)")
    ax.set_ylabel("Tumour MASD (mm, log)")
    from scipy import stats
    rho = stats.spearmanr(dic[idx], msd[idx])[0]
    ax.text(.97, .95, f"$\\rho$ = {rho:.2f}", transform=ax.transAxes, ha="right",
            va="top", fontsize=10,
            bbox=dict(fc="white", ec="#cccccc", boxstyle="round,pad=0.35"))
    fig.savefig(figdir / "fig_fp_islands.png")
    plt.close(fig)
    print("\n=== FIG 6 FP islands (tumour MASD per case) ===")
    for r in rows:
        print(f"  {r[0]:<28} mean={r[1]:8.2f} median={r[2]:6.2f} max={r[3]:9.2f} "
              f"n(>20mm)={r[4]}  mean w/o worst case={r[5]:7.2f}")
    print(f"  spearman(Dice, MASD) on the median plan = {rho:.3f}")
    return rows


# ════════════════════════════════════════════════════════════════════════════════
# Figure 7 — tumour size and volume estimation
# ════════════════════════════════════════════════════════════════════════════════
def fig_size(P, figdir):
    from scipy import stats
    f = folds_of(P, MED)
    dic = arm(P, MED, f)
    gt = arm(P, MED, f, metric="gt_volume_mm3") / 1000.0
    pr = arm(P, MED, f, metric="pred_volume_mm3") / 1000.0
    idx = dic.index
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    ax = axes[0]
    ax.scatter(gt[idx], dic[idx], s=40, color=NAVY, alpha=.72, edgecolor="white", lw=.6)
    ax.set_xscale("log")
    ax.set_xlabel("Ground-truth tumour volume (ml, log scale)")
    ax.set_ylabel("Tumour Dice (test)")
    rho, p = stats.spearmanr(gt[idx], dic[idx])
    ax.text(.03, .95, f"$\\rho$ = {rho:.2f}  ($p$ = {p:.3f})", transform=ax.transAxes,
            va="top", fontsize=10, bbox=dict(fc="white", ec="#cccccc", boxstyle="round,pad=0.35"))
    for cid in dic.sort_values().index[:3]:
        ax.annotate(cid.replace("rtum", ""), (gt[cid], dic[cid]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points", color=BROWN)
    ax = axes[1]
    lim = [.2, 80]
    ax.plot(lim, lim, color=GRAY, ls="--", lw=1.0)
    ax.scatter(gt[idx], pr[idx].clip(lower=.2), s=40, color=BROWN, alpha=.72,
               edgecolor="white", lw=.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("Ground-truth tumour volume (ml)")
    ax.set_ylabel("Predicted tumour volume (ml)")
    bias = float(np.median(pr[idx] - gt[idx]))
    ax.text(.03, .95, f"median volume bias\n{bias:+.2f} ml", transform=ax.transAxes,
            va="top", fontsize=9.5, bbox=dict(fc="white", ec="#cccccc", boxstyle="round,pad=0.35"))
    fig.savefig(figdir / "fig_size_vs_dice.png")
    plt.close(fig)

    B = pd.DataFrame({"gt_ml": gt[idx], "dice": dic[idx], "pred_ml": pr[idx]})
    B["bin"] = pd.cut(B.gt_ml, [0, 5, 10, 20, 1e6], labels=["<5", "5-10", "10-20", ">20"])
    print("\n=== FIG 7 tumour size ===")
    print(B.groupby("bin").agg(n=("dice", "size"), dice=("dice", "mean"),
                               gt=("gt_ml", "mean"), pred=("pred_ml", "mean")).round(3).to_string())
    print(f"  spearman(volume, Dice) = {rho:.3f} p={p:.4f}; median volume bias = {bias:+.2f} ml")
    return B


# ════════════════════════════════════════════════════════════════════════════════
# Figure 8 — ensembles
# ════════════════════════════════════════════════════════════════════════════════
def fig_ensembles(R, figdir):
    fams = {
        "ResEnc-L, median plan": ("ENSEMBLE_median_plain_f01", "ENSEMBLE_median_plain_f0123", MED, NAVY),
        "ResEnc-L, iso plan + DA5 + warm-up": ("ENSEMBLE_iso_da5polylrlin_f01",
                                               "ENSEMBLE_iso_da5polylrlin_f0123", ISODA5WU, BROWN),
        "ResEnc-M, median plan": ("ENSEMBLE_medianM_plain_f01", "ENSEMBLE_medianM_plain_f0123",
                                  MEDM, GREEN),
    }
    S = R.set_index("name")
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    out = []
    for lab, (e2, e4, pat, c) in fams.items():
        xs, ys = [], []
        singles = [S.loc[pat % f, "m.test_dice_tumor"] for f in range(4) if (pat % f) in S.index]
        xs.append(1); ys.append(float(np.mean(singles)))
        for k, e in ((2, e2), (4, e4)):
            if e in S.index:
                xs.append(k); ys.append(float(S.loc[e, "m.test_dice_tumor"]))
        ax.plot(xs, ys, color=c, lw=2.0, marker="o", ms=7, label=lab)
        ax.scatter(np.full(len(singles), 1) + np.random.uniform(-.06, .06, len(singles)),
                   singles, s=20, color=c, alpha=.45, edgecolor="none", zorder=1)
        out.append((lab, ys, xs, singles))
    het = S.loc["ENSEMBLE_all8_medianplain_x_isoda5polylrlin", "m.test_dice_tumor"]
    ax.plot(8, het, "*", ms=17, color="#8e6bb5", zorder=6,
            label="heterogeneous 8-member (median $\\times$ iso)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1\n(single fold)", "2", "4", "8"])
    ax.set_xlabel("Ensemble members")
    ax.set_ylabel("Tumour Dice (test)")
    ax.legend(fontsize=8.6, loc="lower right", framealpha=.95)
    ax.grid(axis="x", visible=False)
    fig.savefig(figdir / "fig_ensembles.png")
    plt.close(fig)
    print("\n=== FIG 8 ensembles ===")
    for lab, ys, xs, singles in out:
        print(f"  {lab:<36} " + "  ".join(f"k={k}:{v:.4f}" for k, v in zip(xs, ys)) +
              f"   best single={max(singles):.4f}")
    print(f"  heterogeneous 8-member: {het:.4f}")
    return out


# ════════════════════════════════════════════════════════════════════════════════
# Figure 9 — training dynamics: pretrained vs from scratch
# ════════════════════════════════════════════════════════════════════════════════
def fig_curves(R, figdir):
    def curve(name, metric):
        row = R[R.name == name]
        if not len(row):
            return None
        p = Path(row.iloc[0].run_dir) / "metrics" / metric
        if not p.exists():
            return None
        return _read_metric(p)[1]

    pairs = [("pretrained, 250 epochs", MEDM % 0, NAVY, "-"),
             ("from scratch, 1000 epochs", SCRM % 0, BROWN, "-")]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharex=False)
    for ax, metric, ylab in ((axes[0], "ema_fg_dice", "EMA foreground Dice (validation patches)"),
                             (axes[1], "dice_tumor", "Tumour Dice (validation patches)")):
        for lab, nm, c, ls in pairs:
            s = curve(nm, metric)
            if s is None:
                continue
            ax.plot(s.index, s.values, color=c, ls=ls, lw=1.4, label=lab, alpha=.9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylab)
        ax.axvline(250, color=GRAY, ls=":", lw=1.0)
        ax.text(256, ax.get_ylim()[0] + .02, "250", color=GRAY, fontsize=8.5)
        ax.legend(fontsize=9, loc="lower right")
    fig.savefig(figdir / "fig_training_curves.png")
    plt.close(fig)
    print("\n=== FIG 9 training curves (ResEnc-M, fold 0) ===")
    for lab, nm, _, _ in pairs:
        s = curve(nm, "ema_fg_dice")
        t = curve(nm, "dice_tumor")
        if s is None:
            continue
        print(f"  {lab:<28} epochs={len(s)} ema_final={s.iloc[-1]:.4f} "
              f"ema_max={s.max():.4f}@{s.idxmax()}  tumour_final={t.iloc[-1]:.4f}")
        for e in (25, 50, 100, 250, 500, 1000):
            if e in s.index:
                print(f"      epoch {e:>4}: ema={s.loc[e]:.4f} tumour={t.loc[e]:.4f}")


# ════════════════════════════════════════════════════════════════════════════════
# Figure 10 — anisotropy routing
# ════════════════════════════════════════════════════════════════════════════════
ROUTER = [
    ("rtum101", 1.00, .660, 6.49, .647, 6.63), ("rtum095", 1.09, .622, 2.77, .387, 3.53),
    ("rtum109", 1.09, .802, 9.15, .817, 9.69), ("rtum092", 1.10, .682, 7.61, .695, 4.92),
    ("rtum102", 1.11, .855, 4.62, .849, 4.78), ("rtum110", 1.13, .384, 8.93, .495, 8.14),
    ("rtum099", 1.16, .398, 12.92, .425, 13.34), ("rtum104", 1.16, .851, 2.69, .860, 2.47),
    ("rtum105", 1.17, .630, 5.85, .722, 5.11), ("rtum093", 1.17, .000, 54.83, .000, 54.94),
    ("rtum116", 1.18, .743, 4.08, .743, 4.41), ("rtum112", 1.19, .000, 17.06, .000, 17.93),
    ("rtum115", 1.19, .824, 15.06, .837, 11.62), ("rtum103", 1.21, .818, 2.62, .827, 2.62),
    ("rtum113", 1.21, .633, 6.20, .685, 5.31), ("rtum094", 1.25, .585, 3.12, .722, 2.16),
    ("rtum097", 1.25, .446, 8.96, .476, 8.10), ("rtum091", 1.25, .689, 5.03, .730, 4.67),
    ("rtum106", 1.30, .826, 2.00, .859, 1.48), ("rtum089", 1.32, .270, 14.55, .267, 14.76),
    ("rtum098", 1.34, .797, 7.28, .781, 7.55), ("rtum100", 1.44, .819, 10.90, .815, 11.01),
    ("rtum096", 1.54, .868, 1.64, .904, 1.46), ("rtum111", 1.88, .802, 3.14, .825, 3.03),
    ("rtum114", 1.94, .626, 21.03, .703, 15.99), ("rtum090", 2.81, .561, 18.23, .550, 15.49),
    ("rtum107", 2.86, .762, 120.37, .889, 2.50), ("rtum108", 3.02, .427, 14.94, .419, 15.69),
]
ROUTER_AGG = [("isotropic-only ensemble", .6207, 14.003, 4.510, None),
              ("median-only ensemble", .6404, 9.262, 3.137, None),
              ("gated, threshold 1.15", .6445, 9.329, 3.144, 6),
              ("gated, threshold 1.2", .6394, 9.424, 3.675, 13),
              ("gated, threshold 1.3", .6298, 9.534, 3.719, 18),
              ("gated, threshold 1.5", .6294, 9.531, 3.716, 22),
              ("oracle (per-case best)", .6509, 9.239, 3.617, None)]


def fig_router(figdir):
    from scipy import stats
    D = pd.DataFrame(ROUTER, columns=["case", "aniso", "iso_d", "iso_hd", "med_d", "med_hd"])
    D["delta"] = D.med_d - D.iso_d
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3),
                             gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    ax.axhline(0, color="#444444", lw=1.0)
    col = np.where(D.delta >= 0, NAVY, BROWN)
    ax.scatter(D.aniso, D.delta, s=44, c=col, alpha=.75, edgecolor="white", lw=.6)
    ax.axvline(1.15, color=GREEN, ls="--", lw=1.2)
    ax.text(1.155, ax.get_ylim()[1] * .92, "best gate (1.15)", color=GREEN, fontsize=8.5)
    rho, p = stats.spearmanr(D.aniso, D.delta)
    ax.text(.97, .06, f"$\\rho$ = {rho:.2f}  ($p$ = {p:.2f})", transform=ax.transAxes,
            ha="right", fontsize=9.5,
            bbox=dict(fc="white", ec="#cccccc", boxstyle="round,pad=0.35"))
    ax.set_xlabel("Anisotropy ratio of the case (largest / smallest spacing)")
    ax.set_ylabel("Tumour Dice:  median $-$ isotropic")
    ax.text(.02, .95, "median plan wins", transform=ax.transAxes, va="top",
            fontsize=8.5, color=NAVY)
    ax.text(.02, .06, "isotropic plan wins", transform=ax.transAxes, va="bottom",
            fontsize=8.5, color=BROWN)

    ax = axes[1]
    labs = [r[0] for r in ROUTER_AGG]
    vals = [r[1] for r in ROUTER_AGG]
    cols = [BROWN, NAVY, GREEN, GREEN, GREEN, GREEN, "#8e6bb5"]
    ax.barh(range(len(labs)), vals, color=cols, alpha=.72, height=.62,
            edgecolor="#333333", lw=.6)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(.58, .67)
    ax.set_xlabel("Tumour Dice of the 4-fold ensemble (test)")
    for i, v in enumerate(vals):
        ax.text(v + .0012, i, f"{v:.4f}", va="center", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    fig.savefig(figdir / "fig_router.png")
    plt.close(fig)
    print("\n=== FIG 10 anisotropy routing ===")
    print(f"  spearman(anisotropy, median-iso delta) = {rho:.3f} (p={p:.3f})")
    print(f"  median plan wins on {int((D.delta>0).sum())}/{len(D)} cases")
    for r in ROUTER_AGG:
        print(f"  {r[0]:<26} Dice={r[1]:.4f} HD95={r[2]:6.3f} MASD={r[3]:.3f}"
              + (f"  (iso used on {r[4]} cases)" if r[4] else ""))
    return D


# ════════════════════════════════════════════════════════════════════════════════
# Figure 11 — field of view
# ════════════════════════════════════════════════════════════════════════════════
def fig_fov(R, figdir):
    S = R.set_index("name")
    key = "nnUNetTrainer1e3_250e_DA5Segord0__nnUNetResEncUNetLPlans__3d_fullres__fold0"
    rows = []
    for ds, lab in (("001", "DS001\nno crop"), ("002", "DS002\ncrop $-500$ HU"),
                    ("003", "DS003\nlabel crop")):
        r = R[(R.ds == ds) & (R.name == key)]
        if len(r):
            rows.append((lab, r.iloc[0]))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax = axes[0]
    w = .2
    for j, c in enumerate(CLASSES):
        v = [float(r[f"m.test_dice_{c}"]) for _, r in rows]
        ax.bar(np.arange(len(rows)) + (j - 1.5) * w, v, width=w,
               color=[NAVY, BROWN, GREEN, "#8e6bb5"][j], alpha=.78,
               edgecolor="#333333", lw=.5, label=NICE[c])
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_ylabel("Dice on the 28 test cases")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8.6, ncol=4, loc="upper center", framealpha=.95)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    full = R[R.name == "DS003_eval_fullimage"].iloc[0]
    orac = R[R.name == "DS003_eval_labelcrop_oracle"].iloc[0]
    x = np.arange(len(CLASSES))
    ax.bar(x - .19, [float(full[f"m.test_dice_{c}"]) for c in CLASSES], width=.38,
           color=BROWN, alpha=.78, edgecolor="#333333", lw=.5,
           label="evaluated on the full image")
    ax.bar(x + .19, [float(orac[f"m.test_dice_{c}"]) for c in CLASSES], width=.38,
           color=NAVY, alpha=.78, edgecolor="#333333", lw=.5,
           label="evaluated inside the label crop")
    ax.set_xticks(x); ax.set_xticklabels([NICE[c] for c in CLASSES])
    ax.set_ylabel("Dice of the DS003 model (test)")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8.8, loc="lower right", framealpha=.95)
    ax.grid(axis="x", visible=False)
    fig.savefig(figdir / "fig_fov.png")
    plt.close(fig)
    print("\n=== FIG 11 field of view ===")
    for lab, r in rows:
        print(f"  {lab.replace(chr(10),' '):<22} " +
              "  ".join(f"{c[:4]}={float(r[f'm.test_dice_{c}']):.4f}" for c in CLASSES) +
              f"  fg={float(r['m.test_dice_fg']):.4f}")
    print("  DS003 evaluated full image  : " +
          "  ".join(f"{c[:4]}={float(full[f'm.test_dice_{c}']):.4f}" for c in CLASSES))
    print("  DS003 evaluated in the crop : " +
          "  ".join(f"{c[:4]}={float(orac[f'm.test_dice_{c}']):.4f}" for c in CLASSES))


# ════════════════════════════════════════════════════════════════════════════════
# Extra printed tables
# ════════════════════════════════════════════════════════════════════════════════
def print_tables(R, P):
    S = R.set_index("name")
    print("\n=== TABLE: per-class test performance of the selected model family ===")
    for lab, nm in (("median 4-fold ensemble", "ENSEMBLE_median_plain_f0123"),
                    ("iso 4-fold ensemble", "ENSEMBLE_iso_da5polylrlin_f0123"),
                    ("heterogeneous 8", "ENSEMBLE_all8_medianplain_x_isoda5polylrlin")):
        if nm not in S.index:
            continue
        r = S.loc[nm]
        print(f"  {lab}")
        for c in CLASSES + ["fg"]:
            print(f"    {c:<9} dice={float(r[f'm.test_dice_{c}']):.4f} "
                  f"nsd={float(r[f'm.test_nsd5_{c}']):.4f} "
                  f"masd={float(r[f'm.test_masd_{c}']):7.3f} "
                  f"hd95={float(r[f'm.test_hd95_{c}']):8.3f} "
                  f"volrmse={float(r[f'm.test_volrmse_{c}']):.0f}")

    print("\n=== TABLE: checkpoint best vs final (paired, tumour Dice, test) ===")
    for base, lab in [(MEDL_SCR % 0, "DS004 ResEnc-L median, scratch"),
                      ("nnUNetTrainer__ResEncLISO__3d_fullres__fold0", "DS004 ResEnc-L iso, scratch"),
                      ("nnUNetTrainerDA5__ResEncLMedian__3d_fullres__fold0", "DS004 median DA5, scratch"),
                      ("nnUNetTrainerDA5__ResEncLISO__3d_fullres__fold0", "DS004 iso DA5, scratch"),
                      ("nnUNetTrainer__testPlainConv__3d_fullres__fold0", "DS001 PlainConv median, scratch")]:
        b = P[(P.name == base) & (P.subset == "test") & (P.class_name == "tumor")].set_index("case_id").dice
        f = P[(P.name == base + "__final") & (P.subset == "test") & (P.class_name == "tumor")].set_index("case_id").dice
        if not len(b) or not len(f):
            continue
        i = b.index.intersection(f.index)
        d = f[i] - b[i]
        print(f"  {lab:<36} best={b[i].mean():.4f} final={f[i].mean():.4f} "
              f"delta={d.mean():+.4f} final wins {int((d>0).sum())}/{len(d)} "
              f"p={wilcoxon_p(f[i], b[i]):.3f}")

    print("\n=== TABLE: connected-component post-processing ===")
    pp = R[R.experiment == "Dataset004_PostprocCC_Ablation"]
    for _, r in pp.sort_values("name").iterrows():
        print(f"  {r['name']:<24} chain={str(r.get('p.pp_chain')):<20} " +
              "  ".join(f"{c[:4]}={float(r[f'm.test_dice_{c}']):.4f}" for c in CLASSES) +
              f"  fg={float(r['m.test_dice_fg']):.4f} hd95tum={float(r['m.test_hd95_tumor']):7.3f} "
              f"masdtum={float(r['m.test_masd_tumor']):6.3f}")

    print("\n=== TABLE: cost (median seconds per epoch, by plan) ===")
    rows = []
    for _, r in R[R.lifecycle_stage == "active"].iterrows():
        p = Path(r.run_dir) / "metrics" / "epoch_duration_s"
        if not p.exists():
            continue
        _, s = _read_metric(p)
        if s is None or len(s) < 20:
            continue
        rows.append(dict(ds=r.ds, plans=r.get("t.plans"), node=r.get("t.node"),
                         n=len(s), sec=s.median(), h=len(s) * s.median() / 3600))
    C = pd.DataFrame(rows)
    print(C.groupby(["ds", "plans"]).agg(runs=("sec", "size"), sec_per_epoch=("sec", "median"),
                                         epochs=("n", "median"), hours=("h", "median")).round(1).to_string())

    print("\n=== TABLE: reference points (from-scratch DS001 baselines and TotalSegmentator) ===")
    for nm in ["TotalSegmentator_Full_Metrics",
               "nnUNetTrainer__testPlainConv__3d_fullres__fold0",
               "nnUNetTrainer__testPlainConvISO__3d_fullres__fold0",
               "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres__fold0",
               "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres_iso__fold0",
               "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres_resenc__fold0",
               "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres_resenc_iso__fold0"]:
        if nm not in S.index:
            continue
        r = S.loc[nm]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        print(f"  {nm[:66]:<66} " +
              "  ".join(f"{c[:4]}={float(r[f'm.test_dice_{c}']):.4f}" for c in CLASSES) +
              f"  fg={float(r['m.test_dice_fg']):.4f}  params={r.get('p.total_params_M')}")



# ════════════════════════════════════════════════════════════════════════════════
# Figure 12 — where the difficulty lives: classes and annotated strata
# ════════════════════════════════════════════════════════════════════════════════
def fig_classes_strata(P, figdir):
    """(a) per-class per-case Dice on the test set; (b) tumour Dice by annotated stratum."""
    f = folds_of(P, MED)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4),
                             gridspec_kw={"width_ratios": [1, 1.35]})

    ax = axes[0]
    data = [arm(P, MED, f, cls=c).dropna().values for c in CLASSES]
    bp = ax.boxplot(data, patch_artist=True, widths=.58, showfliers=False,
                    medianprops=dict(color="#222222", lw=1.5))
    for b, c in zip(bp["boxes"], [NAVY2, BROWN, NAVY2, NAVY2]):
        b.set(facecolor=c, alpha=.6, edgecolor="#333333", lw=.8)
    for i, v in enumerate(data):
        ax.scatter(np.full(len(v), i + 1) + np.random.uniform(-.16, .16, len(v)), v,
                   s=14, color="#333333", alpha=.45, edgecolor="none", zorder=3)
    ax.set_xticklabels([NICE[c] for c in CLASSES])
    ax.set_ylabel("Per-case Dice (test)")
    ax.set_ylim(-.03, 1.0)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    d = P[(P.name.isin([MED % i for i in f])) & (P.subset == "trainval") &
          (P.class_name == "tumor")]
    groups, labels, colors = [], [], []
    for col, order, c in (("difficulty", ["easy", "medium", "difficult"], NAVY),
                          ("type", ["ADC", "ADC borderline", "TNE", "Other"], BROWN),
                          ("phase", ["Portal", "Arterial", "Doble"], GREEN)):
        for lev in order:
            v = d[d[col] == lev].groupby("case_id").dice.mean()
            if len(v) < 2:
                continue
            groups.append(v.values)
            labels.append(f"{lev}\n($n$={len(v)})")
            colors.append(c)
    pos = []
    x = 0
    prev = colors[0]
    for c in colors:
        if c != prev:
            x += .8
            prev = c
        x += 1
        pos.append(x)
    bp = ax.boxplot(groups, positions=pos, patch_artist=True, widths=.62, showfliers=False,
                    medianprops=dict(color="#222222", lw=1.5))
    for b, c in zip(bp["boxes"], colors):
        b.set(facecolor=c, alpha=.42, edgecolor="#333333", lw=.8)
    for p, v in zip(pos, groups):
        ax.scatter(np.full(len(v), p) + np.random.uniform(-.17, .17, len(v)), v,
                   s=13, color="#333333", alpha=.45, edgecolor="none", zorder=3)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Tumour Dice, own-fold validation")
    ax.set_ylim(-.03, 1.0)
    ax.grid(axis="x", visible=False)
    for lab, c, xs in (("difficulty", NAVY, pos[:3]), ("tumour type", BROWN, pos[3:7]),
                       ("contrast phase", GREEN, pos[7:])):
        ax.text(np.mean(xs), 1.02, lab, ha="center", fontsize=9, color=c,
                transform=ax.get_xaxis_transform())
    fig.savefig(figdir / "fig_classes_strata.png")
    plt.close(fig)

    print("\n=== FIG 12 classes and strata ===")
    for c, v in zip(CLASSES, data):
        print(f"  {c:<9} mean={v.mean():.4f} median={np.median(v):.4f} sd={v.std():.4f} "
              f"min={v.min():.4f} n(<0.5)={int((v<0.5).sum())}")
    for col, order in (("difficulty", ["easy", "medium", "difficult"]),
                       ("type", ["ADC", "ADC borderline", "TNE", "Other"]),
                       ("phase", ["Portal", "Arterial", "Doble"])):
        print(f"  -- {col} --")
        for lev in order:
            v = d[d[col] == lev].groupby("case_id").dice.mean()
            if len(v):
                print(f"     {lev:<16} n={len(v):3d} tumour Dice={v.mean():.4f} (sd {v.std():.4f})")



# ════════════════════════════════════════════════════════════════════════════════
# Inference-variant tables — checkpoint (best vs final) and TTA (on vs off)
# ════════════════════════════════════════════════════════════════════════════════
def print_inference_tables(P, pairs=None):
    """Fold-matched, case-paired contrasts for the two inference-only ablations.

    Both variants re-infer the SAME trained weights as MED, so every fold that MED
    has is in principle available; we still fold-match explicitly because a job may
    have failed. The baseline is MED (best checkpoint, TTA on).
    """
    if pairs is None:
        pairs = [("CHECKPOINT  final - best", MEDFIN, MED),
                 ("TTA         off - on", MEDNOTT, MED)]
    for label, pat, base in pairs:
        fa, fb = folds_of(P, pat), folds_of(P, base)
        print(f"\n=== {label}   variant folds={fa}  baseline folds={fb}")
        if not fa:
            print("    no runs found yet — jobs not finished?")
            continue

        # per-fold tumour Dice, so a single bad fold is visible rather than averaged away
        print("    per-fold tumour Dice (test):")
        for f in sorted(set(fa) & set(fb)):
            v = arm(P, pat, [f]); b = arm(P, base, [f])
            print(f"      fold {f}: baseline {b.mean():.4f}  variant {v.mean():.4f}"
                  f"  delta {v.mean() - b.mean():+.4f}")

        for cls in CLASSES:
            for metric in (["dice", "nsd5", "masd", "hd95"] if cls == "tumor" else ["dice"]):
                A, B, common = paired(P, pat, base, fa, fb, cls=cls, metric=metric)
                if A is None:
                    continue
                d = A - B
                lo, hi = ci95(d)
                print(f"    {cls:<9} {metric:<5} k={len(common)} n={len(d)}  "
                      f"base={B.mean():.4f} var={A.mean():.4f}  "
                      f"delta={d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  "
                      f"p={wilcoxon_p(A, B):.4f}  variant better on {(d > 0).sum()}/{len(d)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlruns", default=str(PROJECT_ROOT / "experiments" / "mlruns"))
    ap.add_argument("--splits", default=str(PROJECT_ROOT / "experiments" / "nnunet" /
                                            "nnUNet_raw" / "metadata" / "splits" / "kfold_cv.json"))
    ap.add_argument("--figdir", default=str(PROJECT_ROOT / "thesis-latex" / "latex" /
                                            "figure" / "Chapter4"))
    a = ap.parse_args()
    np.random.seed(0)
    figdir = Path(a.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    R = load_runs(Path(a.mlruns))
    R = R[R.lifecycle_stage == "active"].reset_index(drop=True)
    P = load_per_case(R, Path(a.splits))
    print(f"loaded {len(R)} active runs, {P.run_id.nunique()} of them with per-case metrics")

    fig_forest(P, figdir)
    fig_stages(P, figdir)
    fig_warmup(P, figdir)
    fig_val_test(R, P, figdir)
    fig_case_profile(P, figdir)
    fig_fp_islands(P, figdir)
    fig_size(P, figdir)
    fig_ensembles(R, figdir)
    fig_curves(R, figdir)
    fig_router(figdir)
    fig_fov(R, figdir)
    fig_classes_strata(P, figdir)
    print_tables(R, P)
    print_inference_tables(P)
    print(f"\nfigures written to {figdir}")


if __name__ == "__main__":
    main()
