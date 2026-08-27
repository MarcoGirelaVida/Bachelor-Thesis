"""
make_results_tables.py
======================
Emits every table of the "Results" half of the Results & Analysis chapter, in
one canonical format, as LaTeX bodies on standard output.

The canonical row is always the same nine columns:

    Setting | k | Dice_tumour | NSD5_tumour | MASD_tumour | HD95_tumour |
            | Dice_{pancreas,veins,arteries} | Delta Dice_tumour | p

so that every experiment of the chapter reads identically.  All numbers in a
given table are **fold-matched**: they are computed only over the folds that
every arm of that table actually has, and `k` states how many those are.  The
per-fold predictions are averaged per case first, so `Delta` and `p` are paired
over the 28 held-out test cases (two-sided Wilcoxon signed-rank).

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/make_results_tables.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analysis.make_results_figures import (  # noqa: E402
    CLASSES, ISO, ISO6, ISODA5WU, DA5, DA5O, DA5S, FTV, MED, MEDM, SCRM, TOPK,
    W3ISO, W3MED, WUMED, WUMEDDA5, WUISO, ISODA5, MEDL_SCR, MEDFIN, MEDNOTT,
    arm, folds_of, load_per_case, load_runs, wilcoxon_p,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OTHER = ["pancreas", "veins", "arteries"]


# ════════════════════════════════════════════════════════════════════════════════
# The canonical row
# ════════════════════════════════════════════════════════════════════════════════
def row(P, pat, folds, subset="test"):
    """Canonical metric row of one configuration over a fixed set of folds."""
    out = {}
    for m in ("dice", "nsd5", "masd", "hd95"):
        s = arm(P, pat, folds, subset=subset, cls="tumor", metric=m)
        out[m] = np.nan if s is None else float(s.mean())
        # the per-case distributions are heavy-tailed on this cohort, so the
        # median is reported next to the mean throughout the chapter
        out[m + "_med"] = np.nan if s is None else float(s.median())
    o = [arm(P, pat, folds, subset=subset, cls=c, metric="dice") for c in OTHER]
    out["other"] = np.nan if any(x is None for x in o) else float(np.mean([x.mean() for x in o]))
    out["percase"] = arm(P, pat, folds, subset=subset, cls="tumor", metric="dice")
    out["k"] = len(folds)
    return out


def contrast(P, arms, baseline=0, subset="test", match=True):
    """Build a fold-matched table. `arms` is a list of (label, pattern).

    Returns a DataFrame with the canonical columns; Delta and p are paired
    against `arms[baseline]` over the cases both arms share.
    """
    have = {lab: folds_of(P, pat) for lab, pat in arms}
    common = sorted(set.intersection(*[set(v) for v in have.values()])) if match else None
    rows = []
    for i, (lab, pat) in enumerate(arms):
        folds = common if match else have[lab]
        if not folds:
            continue
        r = row(P, pat, folds, subset=subset)
        r["label"] = lab
        rows.append(r)
    if not rows:
        return pd.DataFrame()
    base = rows[baseline]
    for r in rows:
        if r is base or r["percase"] is None or base["percase"] is None:
            r["delta"], r["p"], r["wins"] = np.nan, np.nan, np.nan
            continue
        idx = r["percase"].index.intersection(base["percase"].index)
        d = (r["percase"][idx] - base["percase"][idx])
        r["delta"] = float(d.mean())
        r["p"] = wilcoxon_p(r["percase"][idx].values, base["percase"][idx].values)
        r["wins"] = int((d > 0).sum())
        r["n"] = len(d)
    D = pd.DataFrame(rows).drop(columns=["percase"])
    return D


# ════════════════════════════════════════════════════════════════════════════════
# LaTeX emission
# ════════════════════════════════════════════════════════════════════════════════
def fmt(v, nd=3, dash="---"):
    return dash if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def latex(D, caption, label, best_cols=("dice", "dice_med", "nsd5", "other"),
          worst_cols=("masd", "hd95"), note=""):
    """Emit the canonical nine-column table."""
    if D.empty:
        return f"% (no runs for {label})\n"
    hi = {c: D[c].max() for c in best_cols if c in D}
    lo = {c: D[c].min() for c in worst_cols if c in D}

    def cell(r, c, nd):
        v = r[c]
        if isinstance(v, float) and np.isnan(v):
            return "---"
        s = f"{v:.{nd}f}"
        if (c in hi and np.isclose(v, hi[c])) or (c in lo and np.isclose(v, lo[c])):
            s = r"\textbf{" + s + "}"
        return s

    L = []
    L.append(r"\begin{table}[htbp]")
    L.append(r"\centering\small")
    L.append(r"\begin{tabular}{l c cc ccc c cc}")
    L.append(r"\toprule")
    L.append(r"\textbf{Setting} & $k$ & \textbf{Dice}$\uparrow$ & \textbf{Dice}$_{\text{med}}\uparrow$ & "
             r"\textbf{NSD}$_5\uparrow$ & \textbf{MASD}$\downarrow$ & \textbf{HD}$_{95}\downarrow$ & "
             r"\textbf{Dice}$_{\text{p/v/a}}\uparrow$ & $\Delta$ & $p$ \\")
    L.append(r"\midrule")
    for _, r in D.iterrows():
        pv = "---" if (isinstance(r["p"], float) and np.isnan(r["p"])) else (
            r"\textbf{" + f"{r['p']:.3f}" + "}" if r["p"] < 0.05 else f"{r['p']:.3f}")
        dv = "---" if (isinstance(r["delta"], float) and np.isnan(r["delta"])) else f"{r['delta']:+.3f}"
        L.append(f"{r['label']} & {int(r['k'])} & {cell(r,'dice',3)} & {cell(r,'dice_med',3)} & "
                 f"{cell(r,'nsd5',3)} & {cell(r,'masd',2)} & {cell(r,'hd95',2)} & "
                 f"{cell(r,'other',3)} & {dv} & {pv} \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\caption{" + caption + (" " + note if note else "") + r"}")
    L.append(r"\label{" + label + r"}")
    L.append(r"\end{table}")
    return "\n".join(L) + "\n"


def emit(name, D, caption, label, note=""):
    print(f"\n%% ─── {name} " + "─" * max(0, 60 - len(name)))
    print(latex(D, caption, label, note=note))
    # machine-readable echo so the numbers can be checked without reading LaTeX
    cols = [c for c in ("label", "k", "dice", "dice_med", "nsd5", "masd", "hd95",
                        "other", "delta", "p", "wins") if c in D]
    if not D.empty:
        print("% " + D[cols].round(4).to_string(index=False).replace("\n", "\n% "))


# ════════════════════════════════════════════════════════════════════════════════
def perclass_latex(R, entries, caption, label):
    """Per-class table (used for the reference points and the selected model)."""
    S = R.set_index("name")
    L = [r"\begin{table}[htbp]", r"\centering\small",
         r"\begin{tabular}{l ccccc}", r"\toprule",
         r"\textbf{Class} & \textbf{Dice}$\uparrow$ & \textbf{NSD}$_5\uparrow$ & "
         r"\textbf{MASD}$\downarrow$ & \textbf{HD}$_{95}\downarrow$ & "
         r"\textbf{VolRMSE}$\downarrow$ \\", r"\midrule"]
    for lab, nm in entries:
        if nm not in S.index:
            continue
        r = S.loc[nm]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        for c, cn in [("pancreas", "Pancreas"), ("tumor", "Tumour"),
                      ("veins", "Veins"), ("arteries", "Arteries"), ("fg", "Mean foreground")]:
            if c == "fg":
                L.append(r"\midrule")
            L.append(f"{cn} & {float(r[f'm.test_dice_{c}']):.3f} & {float(r[f'm.test_nsd5_{c}']):.3f} & "
                     f"{float(r[f'm.test_masd_{c}']):.2f} & {float(r[f'm.test_hd95_{c}']):.2f} & "
                     f"{float(r[f'm.test_volrmse_{c}']):,.0f} \\\\".replace(",", "\\,"))
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{" + caption + r"}",
          r"\label{" + label + r"}", r"\end{table}"]
    print("\n".join(L))


# ════════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlruns", default=str(PROJECT_ROOT / "experiments" / "mlruns"))
    ap.add_argument("--splits", default=str(PROJECT_ROOT / "experiments" / "nnunet" /
                                            "nnUNet_raw" / "metadata" / "splits" / "kfold_cv.json"))
    a = ap.parse_args()
    R = load_runs(Path(a.mlruns))
    R = R[R.lifecycle_stage == "active"]
    P = load_per_case(R, Path(a.splits))
    print(f"% loaded {len(R)} runs, {P.name.nunique()} of them with per-case metrics")

    NOTE = (r"All rows are fold-matched over the $k$ folds every arm has; the tumour columns "
            r"are Dice, NSD$_5$, MASD (mm) and HD$_{95}$ (mm); \textbf{Dice}$_{\text{p/v/a}}$ is "
            r"the mean Dice of pancreas, veins and arteries. $\Delta$ and $p$ are the paired "
            r"difference in tumour Dice against the first row over the $28$ test cases "
            r"(two-sided Wilcoxon).")

    # ── Preprocessing: field of view ────────────────────────────────────────────
    emit("field of view", contrast(P, [
        ("DS001 --- no crop", "nnUNetTrainer1e3_250e_DA5Segord0__nnUNetResEncUNetLPlans__3d_fullres__fold%d"),
    ]), "", "tab:fov")

    # ── Preprocessing: spacing / encoder depth ──────────────────────────────────
    emit("spacing, uncontrolled", contrast(P, [
        ("Isotropic $1$\\,mm (7 stages)", ISO),
        ("Median spacing (6 stages)", MED),
    ]), "Spacing as originally run.", "tab:spacing_raw", NOTE)

    emit("spacing, stage-controlled", contrast(P, [
        ("Isotropic $1$\\,mm, \\textbf{7} stages", ISO),
        ("Isotropic $1$\\,mm, \\textbf{6} stages", ISO6),
        ("Median spacing, \\textbf{6} stages", MED),
    ]), "Spacing with the encoder depth controlled.", "tab:spacing", NOTE)

    # ── Architecture ────────────────────────────────────────────────────────────
    emit("architecture", contrast(P, [
        ("ResEnc-M", MEDM),
        ("ResEnc-L", MED),
    ]), "Network size, median plan, fine-tuned.", "tab:arch", NOTE)

    # ── Pretraining ─────────────────────────────────────────────────────────────
    emit("pretraining", contrast(P, [
        ("Random init., $1000$ epochs", SCRM),
        ("Fine-tuned, $250$ epochs", MEDM),
    ]), "Initialisation, ResEnc-M median plan.", "tab:pretrain", NOTE)

    emit("pretraining, ResEnc-L", contrast(P, [
        ("Random init., $1000$ epochs", MEDL_SCR),
        ("Fine-tuned, $250$ epochs", MED),
    ]), "Initialisation, ResEnc-L median plan.", "tab:pretrain_l", NOTE)

    # ── Data augmentation ───────────────────────────────────────────────────────
    emit("augmentation (k=4 pair)", contrast(P, [
        ("Default (3D anisotropic suite)", MED),
        ("DA5", DA5),
    ]), "Augmentation, median plan, four folds.", "tab:aug4", NOTE)

    emit("augmentation (all variants, k=2)", contrast(P, [
        ("Default (3D anisotropic suite)", MED),
        ("DA5", DA5),
        ("DA5Segord0", DA5S),
        ("DA5ord0", DA5O),
    ]), "Augmentation suites, median plan.", "tab:aug", NOTE)

    emit("augmentation on the 7-stage iso plan", contrast(P, [
        ("Default augmentation", ISO),
        ("DA5", ISODA5),
    ]), "Augmentation on the isotropic seven-stage plan.", "tab:aug_iso", NOTE)

    # ── Learning-rate schedule ──────────────────────────────────────────────────
    emit("warm-up, median + default DA", contrast(P, [
        ("PolyLR", MED), ("PolyLR + warm-up", WUMED)]),
        "Warm-up, median plan, default augmentation.", "tab:wu_a", NOTE)
    emit("warm-up, median + DA5", contrast(P, [
        ("PolyLR", DA5), ("PolyLR + warm-up", WUMEDDA5)]),
        "Warm-up, median plan, DA5.", "tab:wu_b", NOTE)
    emit("warm-up, iso + default DA", contrast(P, [
        ("PolyLR", ISO), ("PolyLR + warm-up", WUISO)]),
        "Warm-up, isotropic seven-stage plan, default augmentation.", "tab:wu_c", NOTE)
    emit("warm-up, iso + DA5", contrast(P, [
        ("PolyLR", ISODA5), ("PolyLR + warm-up", ISODA5WU)]),
        "Warm-up, isotropic seven-stage plan, DA5.", "tab:wu_d", NOTE)

    # ── Loss ────────────────────────────────────────────────────────────────────
    emit("loss", contrast(P, [
        ("Dice $+$ cross-entropy", ISODA5WU),
        ("Focal Tversky", FTV),
        ("Dice $+$ Top-K $10$", TOPK),
    ]), "Loss function, isotropic plan with DA5 and warm-up.", "tab:loss", NOTE)

    # ── Sampling ────────────────────────────────────────────────────────────────
    emit("sampling, median", contrast(P, [
        ("Default foreground sampling", MED),
        ("Tumour $\\times 3$", W3MED)]),
        "Tumour-weighted foreground sampling, median plan.", "tab:samp_med", NOTE)
    emit("sampling, iso", contrast(P, [
        ("Default foreground sampling", ISODA5WU),
        ("Tumour $\\times 3$", W3ISO)]),
        "Tumour-weighted foreground sampling, isotropic plan.", "tab:samp_iso", NOTE)

    # validation counterpart of the sampling experiment
    for lab, pats in (("median", (MED, W3MED)), ("iso", (ISODA5WU, W3ISO))):
        D = contrast(P, [("default", pats[0]), ("tumour x3", pats[1])], subset="trainval")
        print(f"\n% sampling on OWN-FOLD VALIDATION ({lab}):")
        print("% " + D[["label", "k", "dice", "delta", "p"]].round(4).to_string(index=False).replace("\n", "\n% "))

    # ── Checkpoint ──────────────────────────────────────────────────────────────
    print("\n%% ─── checkpoint best vs final " + "─" * 30)
    for base, lab in [(MEDL_SCR % 0, "ResEnc-L median, scratch"),
                      ("nnUNetTrainer__ResEncLISO__3d_fullres__fold0", "ResEnc-L iso, scratch"),
                      ("nnUNetTrainerDA5__ResEncLMedian__3d_fullres__fold0", "ResEnc-L median + DA5, scratch"),
                      ("nnUNetTrainerDA5__ResEncLISO__3d_fullres__fold0", "ResEnc-L iso + DA5, scratch"),
                      ("nnUNetTrainer__testPlainConv__3d_fullres__fold0", "DS001 PlainConv median, scratch"),
                      (MED % 0, "ResEnc-L median, fine-tuned")]:
        b = P[(P.name == base) & (P.subset == "test") & (P.class_name == "tumor")].set_index("case_id")
        f = P[(P.name == base + "__final") & (P.subset == "test") & (P.class_name == "tumor")].set_index("case_id")
        if not len(b) or not len(f):
            print(f"% {lab:<32} (no __final run)")
            continue
        i = b.index.intersection(f.index)
        d = f.dice[i] - b.dice[i]
        print(f"{lab} & {b.dice[i].mean():.3f} & {f.dice[i].mean():.3f} & {d.mean():+.3f} & "
              f"{b.hd95[i].mean():.2f} & {f.hd95[i].mean():.2f} & "
              f"{wilcoxon_p(f.dice[i], b.dice[i]):.3f} \\\\   % wins {int((d>0).sum())}/{len(d)}")

    # ── TTA ─────────────────────────────────────────────────────────────────────
    # Both arms share the trained checkpoints and the keep-largest-component step;
    # only nnU-Net's --disable_tta flag differs (which is what puts __nott in the tag).
    emit("TTA on/off", contrast(P, [
        ("Mirroring TTA (default)", MED),
        ("No TTA", MEDNOTT),
    ]), r"Mirroring test-time augmentation switched off on the selected "
        r"configuration, all four folds.", "tab:tta")

    # ── Reference points, per class ─────────────────────────────────────────────
    print("\n%% ─── selected model, per class " + "─" * 30)
    perclass_latex(R, [("median 4-fold ensemble", "ENSEMBLE_median_plain_f0123")],
                   "The selected configuration on the $28$ held-out test cases.",
                   "tab:final_metrics")

    # ── Reference points: from-scratch baselines, tumour-centric canonical row ──
    print("\n%% ─── reference points (single fold 0, DS001) " + "─" * 16)
    for lab, nm in [("TotalSegmentator (off the shelf)", "TotalSegmentator_Full_Metrics"),
                    ("Plain U-Net, median, 1000 ep.", "nnUNetTrainer__testPlainConv__3d_fullres__fold0"),
                    ("Plain U-Net, iso, 1000 ep.", "nnUNetTrainer__testPlainConvISO__3d_fullres__fold0"),
                    ("Plain U-Net (24\\,GB re-plan), median", "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres__fold0"),
                    ("Plain U-Net (24\\,GB re-plan), iso", "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres_iso__fold0"),
                    ("ResEnc-L, median", "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres_resenc__fold0"),
                    ("ResEnc-L, iso", "nnUNetTrainer_250epochs__nnUNetBaselinesPlans__3d_fullres_resenc_iso__fold0")]:
        S = R.set_index("name")
        if nm not in S.index:
            continue
        r = S.loc[nm]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        g = lambda m, c: float(r[f"m.test_{m}_{c}"])  # noqa: E731
        other = np.mean([g("dice", c) for c in OTHER])
        print(f"{lab} & {g('dice','tumor'):.3f} & {g('nsd5','tumor'):.3f} & {g('masd','tumor'):.2f} & "
              f"{g('hd95','tumor'):.2f} & {other:.3f} \\\\")

    # ── Field of view, per dataset (single fold, DS001/2/3) ─────────────────────
    print("\n%% ─── field of view (fold 0, DA5Segord0 recipe) " + "─" * 14)
    S = R.set_index("name")
    for lab, nm in [("DS001 --- no crop", "nnUNetTrainer1e3_250e_DA5Segord0__nnUNetResEncUNetLPlans__3d_fullres__fold0"),
                    ("DS002 --- crop at $-500$\\,HU", None),
                    ("DS003 --- label crop", None)]:
        pass
    sub = R[R.name.str.contains("DA5Segord0__nnUNetResEncUNetLPlans", na=False)]
    for _, r in sub.iterrows():
        g = lambda m, c: float(r[f"m.test_{m}_{c}"])  # noqa: E731
        other = np.mean([g("dice", c) for c in OTHER])
        print(f"{r.experiment[:34]:<34} & {g('dice','tumor'):.3f} & {g('nsd5','tumor'):.3f} & "
              f"{g('masd','tumor'):.2f} & {g('hd95','tumor'):.2f} & {other:.3f} \\\\")
    fov = R[R.experiment == "Diagnostics_FOV_matching"]
    for _, r in fov.iterrows():
        g = lambda m, c: float(r[f"m.test_{m}_{c}"])  # noqa: E731
        other = np.mean([g("dice", c) for c in OTHER])
        print(f"{r['name'][:34]:<34} & {g('dice','tumor'):.3f} & {g('nsd5','tumor'):.3f} & "
              f"{g('masd','tumor'):.2f} & {g('hd95','tumor'):.2f} & {other:.3f} \\\\")

    # ── Validation counterpart of every main contrast ───────────────────────────
    print("\n%% ─── validation vs test, main contrasts " + "─" * 22)
    MAIN = [
        ("Pretraining (ResEnc-M)", MEDM, SCRM),
        ("ResEnc-L vs ResEnc-M", MED, MEDM),
        ("6 vs 7 encoder stages", ISO6, ISO),
        ("Median vs iso spacing (6 stages)", MED, ISO6),
        ("DA5 vs default augmentation", DA5, MED),
        ("DA5ord0 vs default augmentation", DA5O, MED),
        ("Warm-up, median plan", WUMED, MED),
        ("Warm-up, iso 7-stage plan", ISODA5WU, ISODA5),
        ("Focal Tversky vs Dice+CE", FTV, ISODA5WU),
        ("Dice+TopK10 vs Dice+CE", TOPK, ISODA5WU),
        ("Tumour oversampling x3 (median)", W3MED, MED),
        ("Tumour oversampling x3 (iso)", W3ISO, ISODA5WU),
    ]
    for lab, a_, b_ in MAIN:
        f = sorted(set(folds_of(P, a_)) & set(folds_of(P, b_)))
        if not f:
            print(f"% {lab:<34} (no matched folds)")
            continue
        out = []
        for sub in ("trainval", "test"):
            A = arm(P, a_, f, subset=sub); B = arm(P, b_, f, subset=sub)
            if A is None or B is None:
                out += [float("nan")] * 3
                continue
            i = A.index.intersection(B.index)
            out += [float(A[i].mean()), float(B[i].mean()), float((A[i] - B[i]).mean())]
        print(f"{lab} & {len(f)} & {out[2]:+.3f} & {out[5]:+.3f} \\\\   "
              f"% val {out[0]:.3f} vs {out[1]:.3f} | test {out[3]:.3f} vs {out[4]:.3f}")

    # ── Per-case extremes of the selected configuration ─────────────────────────
    # The 4-fold ensembles have no per-case CSV in the store; their per-case tumour
    # Dice / HD95 come from the routing analysis table (ROUTER).  Everything that is
    # a property of the case (GT volume) or of the other classes is fold-averaged
    # from the median-plan members, which the ensemble is built from.
    print("\n%% ─── per-case extremes (selected 4-fold median ensemble) " + "─" * 6)
    from scripts.analysis.make_results_figures import ROUTER
    ENS = pd.DataFrame(ROUTER, columns=["case", "aniso", "iso_d", "iso_hd", "dice", "hd95"]
                       ).set_index("case")
    fm = folds_of(P, MED)
    gt = P[(P.name == (MED % fm[0])) & (P.subset == "test") & (P.class_name == "tumor")
           ].set_index("case_id").gt_volume_mm3 / 1000.0
    oth = {c: arm(P, MED, fm, cls=c) for c in OTHER}
    ENS = ENS.assign(gt_ml=gt, **{c: oth[c] for c in OTHER}).sort_values("dice")
    for tag, sl in (("worst 4", ENS.head(4)), ("best 4", ENS.tail(4).iloc[::-1])):
        print(f"% -- {tag} by tumour Dice --")
        for cid, r in sl.iterrows():
            print(f"\\texttt{{{cid}}} & {r['dice']:.3f} & {r['hd95']:.2f} & {r['gt_ml']:.1f} & "
                  f"{r['pancreas']:.3f} & {r['veins']:.3f} & {r['arteries']:.3f} \\\\")
    print(f"% cohort tumour Dice: mean={ENS.dice.mean():.3f} median={ENS.dice.median():.3f} "
          f"n(<0.5)={int((ENS.dice < .5).sum())} n(=0)={int((ENS.dice == 0).sum())}")

    # ── TotalSegmentator, per class ─────────────────────────────────────────────
    print("\n%% ─── TotalSegmentator per class " + "─" * 30)
    S = R.set_index("name")
    if "TotalSegmentator_Full_Metrics" in S.index:
        r = S.loc["TotalSegmentator_Full_Metrics"]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        print("% " + "  ".join(f"{c}={float(r[f'm.test_dice_{c}']):.4f}" for c in CLASSES + ["fg"]))

    # ── Ensembles ───────────────────────────────────────────────────────────────
    print("\n%% ─── ensembles: members vs ensemble " + "─" * 25)
    FAM = [
        ("ResEnc-L median", MED, "ENSEMBLE_median_plain_f01", "ENSEMBLE_median_plain_f0123"),
        ("ResEnc-L iso + DA5 + warm-up", ISODA5WU, "ENSEMBLE_iso_da5polylrlin_f01", "ENSEMBLE_iso_da5polylrlin_f0123"),
        ("ResEnc-M median", MEDM, "ENSEMBLE_medianM_plain_f01", "ENSEMBLE_medianM_plain_f0123"),
        ("ResEnc-L median + DA5", DA5, "ENSEMBLE_da5_median_f01", None),
        ("ResEnc-L median DA5Segord0", DA5S, "ENSEMBLE_da5segord0_median_f01", None),
        ("ResEnc-L median DA5ord0", DA5O, "ENSEMBLE_da5ord0_median_f01", None),
        ("ResEnc-L median, tumour $\\times 3$", W3MED, "ENSEMBLE_tumorfgw3_median_f01", None),
        ("ResEnc-M median, from scratch", SCRM, "ENSEMBLE_scratch_medianM_f01", None),
    ]
    S = R.set_index("name")
    for lab, pat, e2, e4 in FAM:
        for nm, folds in ((e2, [0, 1]), (e4, [0, 1, 2, 3])):
            if nm is None or nm not in S.index:
                continue
            have = [f for f in folds if f in folds_of(P, pat)]
            per = [arm(P, pat, [f]) for f in have]
            mm = float(np.mean([x.mean() for x in per])) if per else float("nan")
            bm = float(np.max([x.mean() for x in per])) if per else float("nan")
            r = S.loc[nm]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            g = lambda m, c: float(r[f"m.test_{m}_{c}"])  # noqa: E731
            other = np.mean([g("dice", c) for c in OTHER])
            print(f"{lab} & {len(have)} & {mm:.3f} & {bm:.3f} & {g('dice','tumor'):.3f} & "
                  f"{g('nsd5','tumor'):.3f} & {g('masd','tumor'):.2f} & {g('hd95','tumor'):.2f} & "
                  f"{other:.3f} & {g('dice','tumor')-mm:+.3f} \\\\")

    print("\n%% ─── ensembles: raw " + "─" * 45)
    ens = R[R.name.str.startswith("ENSEMBLE", na=False)]
    for _, r in ens.sort_values("name").iterrows():
        g = lambda m, c: float(r[f"m.test_{m}_{c}"])  # noqa: E731
        other = np.mean([g("dice", c) for c in OTHER])
        print(f"{r['name']:<48} & {g('dice','tumor'):.3f} & {g('nsd5','tumor'):.3f} & "
              f"{g('masd','tumor'):.2f} & {g('hd95','tumor'):.2f} & {other:.3f} \\\\")


if __name__ == "__main__":
    main()
