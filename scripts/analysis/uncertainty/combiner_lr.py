"""
combiner_lr.py
==============
Fit a small L2-logistic-regression that combines the per-voxel uncertainty
signals into one calibrated error-probability, and test — WITHOUT leakage —
whether the combination beats the best single signal on held-out cases.

Why logistic regression (not a NN): with ~28 cases the effective sample size is
"dozens of cases", not "millions of voxels" (voxels within a case are strongly
correlated). LR gives interpretable, comparable coefficients and a calibrated
probability; a NN would overfit and explain nothing.

Feature philosophy (see the design discussion): feed permutation-invariant set
statistics, and give the model BOTH a *consensus* feature (entropy of the mean)
AND *disagreement* features (BALD / epistemic / inter-model JSD) — they are
orthogonal (total = aleatoric + epistemic) and fail in opposite ways. We avoid
collinear triples (entropy_grand = aleatoric + epistemic) and lean on L2.

No leakage: GroupKFold by CASE. Each case is scored by a model that never saw
any of its voxels; the pooled out-of-fold prediction is what we evaluate and
referral-plot. Training uses all error voxels + a capped random sample of correct
voxels per case (imbalance ~1.6%); evaluation always uses the full case.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/combiner_lr.py \
      --unc_dir experiments/nnunet/uncertainty_ensemble/<RUN_TAG>/test \
      --gt_dir  experiments/nnunet/nnUNet_raw/Dataset004_PancreasMultilabelCropped2/labelsTs \
      --gt_suffix _0000
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_uncertainty import (  # noqa: E402
    fast_metrics, sparsification_curve, _random_sparsification, referral_dice,
    gt_crop, write_csv, FRAC_GRID,
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Curated, non-collinear feature set: one consensus + three disagreement axes.
# (entropy_grand / aleatoric are dropped as ~linear combos of these; intermodel_var
#  is dropped as the weaker, correlated twin of intermodel_jsd. Kept configurable.)
FEATURES = ["entropy_median", "bald_median", "epistemic", "intermodel_jsd"]
BEST_SINGLE = "entropy_median"      # baseline to beat


def load_case(case, unc_dir, gt_path, feats):
    z = np.load(unc_dir / f"{case}_ensmaps.npz")
    bbox = tuple(int(v) for v in z["bbox"])
    ref = unc_dir / f"{case}.nii.gz"
    pred = sitk.GetArrayFromImage(sitk.ReadImage(str(ref))).astype(np.uint8)
    z0, z1, y0, y1, x0, x1 = bbox
    pred = pred[z0:z1, y0:y1, x0:x1]
    gtc, _ = gt_crop(gt_path, ref, bbox)
    err = (pred != gtc).astype(np.uint8).ravel()
    X = np.stack([z[f].astype(np.float32).ravel() for f in feats], axis=1)  # [N, F]
    return X, err, pred, gtc


def subsample(X, y, neg_per_pos, rng, max_pos=5000):
    """Per case: sample up to `max_pos` error voxels + `neg_per_pos`× as many
    correct voxels. Capping positives too keeps the pooled training matrix small
    (errors are ~1.6% of ~8M voxels ≈ 130k/case — 'all positives' would explode)."""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if pos.size == 0:
        take_neg = rng.choice(neg, size=min(neg.size, 2000), replace=False)
        return X[take_neg], y[take_neg]
    if pos.size > max_pos:
        pos = rng.choice(pos, size=max_pos, replace=False)
    k = min(neg.size, pos.size * neg_per_pos)
    take_neg = rng.choice(neg, size=k, replace=False)
    idx = np.concatenate([pos, take_neg])
    return X[idx], y[idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unc_dir", required=True)
    ap.add_argument("--gt_dir", default=str(PROJECT_ROOT /
                    "experiments/nnunet/nnUNet_raw/Dataset004_PancreasMultilabelCropped2/labelsTs"))
    ap.add_argument("--gt_suffix", default="_0000")
    ap.add_argument("--features", nargs="+", default=FEATURES)
    ap.add_argument("--neg_per_pos", type=int, default=30)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--C", type=float, default=1.0, help="inverse L2 strength")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    unc = Path(args.unc_dir); feats = list(args.features)
    out = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / unc.parent.name / "combiner_lr"
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc.glob("*_ensmaps.npz"))
    cases = [c for c in cases if (Path(args.gt_dir) / f"{c}{args.gt_suffix}.nii.gz").exists()]
    print(f"=== combiner LR : {len(cases)} cases, features={feats} ===")

    # Load everything once (per-case full arrays kept for leak-free evaluation).
    data = {}
    for c in cases:
        data[c] = load_case(c, unc, Path(args.gt_dir) / f"{c}{args.gt_suffix}.nii.gz", feats)
    rng = np.random.default_rng(0)

    # ── GroupKFold by case → out-of-fold combined score per case ────────────────
    groups = np.arange(len(cases))
    gkf = GroupKFold(n_splits=min(args.n_splits, len(cases)))
    oof_score = {}                     # case -> leak-free P(error) over full case
    coefs = []
    dummy_y = np.zeros(len(cases))
    for tr, te in gkf.split(cases, dummy_y, groups):
        Xtr, ytr = [], []
        for i in tr:
            Xs, ys = subsample(data[cases[i]][0], data[cases[i]][1], args.neg_per_pos, rng)
            Xtr.append(Xs); ytr.append(ys)
        Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
        scaler = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=args.C, class_weight="balanced", max_iter=1000)
        lr.fit(scaler.transform(Xtr), ytr)
        coefs.append(lr.coef_.ravel())
        for i in te:
            X = data[cases[i]][0]
            oof_score[cases[i]] = lr.predict_proba(scaler.transform(X))[:, 1].astype(np.float32)

    # ── Per-case held-out metrics: LR vs best single signal ─────────────────────
    rows = []
    spars_lr, spars_best, ref_lr, ref_best, ref_oracle, ref_random = [], [], [], [], [], []
    bi = feats.index(BEST_SINGLE) if BEST_SINGLE in feats else 0
    for c in cases:
        X, err, pred, gtc = data[c]
        e_oracle = sparsification_curve(err.astype(np.float32), err)
        e_random = _random_sparsification(err)
        s_lr = oof_score[c]
        s_best = X[:, bi]
        au_lr, ap_lr, _, an_lr, es_lr = fast_metrics(s_lr, err, e_oracle, e_random)
        au_b, ap_b, _, an_b, es_b = fast_metrics(s_best, err, e_oracle, e_random)
        prev = float(err.mean())
        rows.append(dict(case=c, err_prevalence=prev,
                         auroc_lr=au_lr, auprc_lr=ap_lr, ause_norm_lr=an_lr,
                         auroc_best=au_b, auprc_best=ap_b, ause_norm_best=an_b,
                         d_auroc=au_lr - au_b, d_auprc=ap_lr - ap_b))
        spars_lr.append(es_lr); spars_best.append(es_b)
        ref_lr.append(referral_dice(s_lr, pred, gtc))
        ref_best.append(referral_dice(s_best, pred, gtc))
        ref_oracle.append(referral_dice(err.astype(np.float32), pred, gtc))
        ref_random.append(referral_dice(rng.random(pred.shape).astype(np.float32), pred, gtc))

    write_csv(out / "per_case_lr_vs_best.csv", rows)

    def m(k):
        v = np.array([r[k] for r in rows], float); v = v[np.isfinite(v)]
        return v.mean(), v.std()
    coef_mean = np.mean(coefs, axis=0); coef_std = np.std(coefs, axis=0)

    # ── Report ──────────────────────────────────────────────────────────────────
    L = [f"# Uncertainty combiner (L2 logistic regression) — {unc.parent.name}", "",
         f"- cases: **{len(cases)}** (GroupKFold by case, {gkf.get_n_splits()} folds, no leakage)",
         f"- features: `{', '.join(feats)}`  |  neg:pos train cap = {args.neg_per_pos}:1, C={args.C}", "",
         "## Held-out combined LR vs best single signal (`%s`)" % BEST_SINGLE, "",
         "| metric | LR combiner | best single | Δ (LR − best) |", "|---|---|---|---|"]
    for name, klr, kb, kd in [("AUROC", "auroc_lr", "auroc_best", "d_auroc"),
                              ("AUPRC", "auprc_lr", "auprc_best", "d_auprc")]:
        a, sa = m(klr); b, sb = m(kb); d, sd = m(kd)
        L.append(f"| {name} | {a:.3f}±{sa:.3f} | {b:.3f}±{sb:.3f} | **{d:+.4f}**±{sd:.4f} |")
    al, sal = m("ause_norm_lr"); ab, sab = m("ause_norm_best")
    L.append(f"| AUSE_norm (↓) | {al:.3f}±{sal:.3f} | {ab:.3f}±{sab:.3f} | {al-ab:+.4f} |")
    n_better = int(np.sum([r["d_auroc"] > 0 for r in rows]))
    L += ["", f"LR wins AUROC on **{n_better}/{len(rows)}** held-out cases.", "",
          "## Standardized LR coefficients (mean ± std across folds)",
          "Larger |coef| = more weight; sign should be positive (more uncertainty → more error).", "",
          "| feature | coef | type |", "|---|---|---|"]
    ftype = {"entropy_median": "consensus", "lc_median": "consensus",
             "bald_median": "disagreement (Median folds)", "epistemic": "disagreement (8 members)",
             "intermodel_jsd": "disagreement (Median vs ISO)", "intermodel_var": "disagreement (Median vs ISO)"}
    order = np.argsort(-np.abs(coef_mean))
    for j in order:
        L.append(f"| {feats[j]} | {coef_mean[j]:+.3f}±{coef_std[j]:.3f} | {ftype.get(feats[j],'')} |")
    L += ["", "Interpretation: if the between-model `intermodel_jsd` keeps a clear positive "
          "coefficient here, it contributes error information the single-model consensus "
          "(`entropy_median`) does not — the core test of the between-model idea. A near-zero "
          "Δ-AUROC with all signals ~0.94 means the signals are largely redundant (ship the "
          "single best); the coefficients still show *which* axes carry independent signal."]
    (out / "report.md").write_text("\n".join(L))

    # ── Plots: referral (LR vs best vs oracle vs random) + coefficient bar ───────
    pdir = out / "plots"; pdir.mkdir(exist_ok=True)
    rl = np.mean(ref_lr, 0); rb = np.mean(ref_best, 0)
    ro = np.mean(ref_oracle, 0); rr = np.mean(ref_random, 0)
    plt.figure(figsize=(7.5, 5))
    plt.plot(FRAC_GRID * 100, rl, "-", lw=2, label="LR combiner (out-of-fold)")
    plt.plot(FRAC_GRID * 100, rb, "-", lw=1.8, label=f"best single ({BEST_SINGLE})")
    plt.plot(FRAC_GRID * 100, ro, "k--", lw=1.4, label="oracle")
    plt.plot(FRAC_GRID * 100, rr, ":", color="gray", lw=1.4, label="random")
    plt.xlabel("% of ROI voxels corrected (most-uncertain first)")
    plt.ylabel("foreground Dice after correction")
    plt.title("Referral — learned combiner vs best single signal")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "referral_lr.png", dpi=130); plt.close()

    plt.figure(figsize=(6.5, 4))
    o = order[::-1]
    plt.barh([feats[j] for j in o], [coef_mean[j] for j in o],
             xerr=[coef_std[j] for j in o], color="#55A868", capsize=3)
    plt.axvline(0, color="gray", lw=1)
    plt.xlabel("standardized coefficient"); plt.title("LR combiner weights")
    plt.tight_layout(); plt.savefig(pdir / "coefficients.png", dpi=130); plt.close()

    np.savez_compressed(out / "curves.npz", frac=FRAC_GRID,
                        referral_lr=rl, referral_best=rb, referral_oracle=ro, referral_random=rr,
                        spars_lr=np.mean(spars_lr, 0), spars_best=np.mean(spars_best, 0),
                        coef_mean=coef_mean, coef_std=coef_std, features=np.array(feats))
    print("\n" + "\n".join(L) + f"\n\n[written] {out}")


if __name__ == "__main__":
    main()
