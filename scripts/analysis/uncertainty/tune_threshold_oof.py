"""
tune_threshold_oof.py
=====================
Phase 4 — fit the post-hoc pancreas/tumour decision threshold on **out-of-fold
training data**, so the 28-case test set stays untouched.

`posthoc_decision_rules.py` showed that re-thresholding the pancreas/tumour
boundary at prob_tumor > theta lifts tumour Dice by ~+0.05, with theta chosen
leave-one-case-out *within the test set*. That is honest as a LOO estimate but
still consumes the test set. This script removes that objection: nnU-Net already
wrote, for every fold, the softmax of its own validation cases
(`fold_k/validation/<case>.npz`, key `probabilities`, already resampled to the
original image geometry). Each of the 88 training cases therefore has a
prediction from the one fold that did **not** train on it — a genuine
out-of-fold softmax, at zero GPU cost. Fit theta there, apply it once to test.

The rule (same as R1) rewrites only the pancreas/tumour decision:

    predicted_tumour(theta) = (argmax in {pancreas, tumour}) and prob_tumor > theta

so voxels the network already assigned to background/veins/arteries are never
touched, and theta = the argmax operating point reproduces the baseline.

**Ensemble size matters.** Pass several `--model_dirs` to average the OOF
softmax of the corresponding members (they are all exported to the same original
geometry, so they average directly). Averaging shrinks the probability of a
small minority class toward the middle, which moves the argmax operating point —
that is the leading hypothesis for why re-thresholding buys almost nothing on a
single model but visibly more on the 8-member test ensemble. Running this script
at 1 and 2 members measures that shift on data the models never trained on.

Reporting is deliberately **robust**: the mean gain over a small case set can be
carried entirely by one or two severely under-segmented cases that the lower
threshold rescues, so median / IQR / win-loss counts and an explicit "rescue"
tally are reported alongside the mean.

Dice for a whole theta grid is computed from two sorted arrays per case
(prob_tumor over the pancreas+tumour mask, and over its GT-tumour subset) via
`searchsorted`, so the sweep costs one pass per case rather than one per theta.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/tune_threshold_oof.py \
      --model_dirs experiments/nnunet/nnUNet_results/Dataset004_PancreasMultilabelCropped2/nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres

  # 2-member OOF pseudo-ensemble (Median + ISO), to see how theta* moves with
  # ensemble size:
  bin/pixi run python scripts/analysis/uncertainty/tune_threshold_oof.py \
      --model_dirs .../nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres \
                   .../nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_uncertainty import write_csv  # noqa: E402

PANCREAS, TUMOR = 1, 2
THETAS = np.round(np.arange(0.02, 0.981, 0.01), 4)


def dice_curve(prob_t, seg, gt):
    """Tumour Dice for every theta in THETAS, in one pass.

    |P(theta)| and |P(theta) & G| are both counts of "how many values exceed
    theta" in a fixed array, so sorting once and using searchsorted gives the
    whole curve. `n_gt` is fixed (GT tumour anywhere in the volume, including
    voxels the network never considered — those are unrecoverable FNs and must
    stay in the denominator)."""
    mask = (seg == PANCREAS) | (seg == TUMOR)
    n_gt = int((gt == TUMOR).sum())
    if n_gt == 0:
        return np.full(THETAS.shape, np.nan), 0
    vals = np.sort(prob_t[mask])
    pos = np.sort(prob_t[mask & (gt == TUMOR)])
    n_pred = vals.size - np.searchsorted(vals, THETAS, side="right")
    n_tp = pos.size - np.searchsorted(pos, THETAS, side="right")
    denom = n_pred + n_gt
    return np.where(denom > 0, 2.0 * n_tp / np.maximum(denom, 1), np.nan), n_gt


def baseline_dice(seg, gt):
    p = seg == TUMOR
    g = gt == TUMOR
    ng = int(g.sum())
    if ng == 0:
        return np.nan
    return 2.0 * int((p & g).sum()) / (int(p.sum()) + ng)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dirs", required=True, nargs="+",
                    help="one or more nnUNet_results/<dataset>/<trainer__plans__config>; "
                         "their OOF softmaxes are averaged into a pseudo-ensemble")
    ap.add_argument("--tag", default=None, help="output dir suffix (default: derived)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--gt_dir", default=str(PROJECT_ROOT / "experiments/nnunet/nnUNet_raw"
                                            / "Dataset004_PancreasMultilabelCropped2/labelsTr"))
    ap.add_argument("--gt_suffix", default="_0000")
    ap.add_argument("--val_subdir", default="validation")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    model_dirs = [Path(m) for m in args.model_dirs]
    gt_dir = Path(args.gt_dir)
    tag = args.tag or ("+".join(m.name.split("__")[1] if "__" in m.name else m.name
                                for m in model_dirs) + f"__n{len(model_dirs)}")
    out_dir = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / \
        f"tune_threshold_oof__{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # case -> fold, taken from the first member; every member must hold the same
    # case in the same fold (they share splits_final.json), which is asserted below.
    jobs = []
    for f in args.folds:
        for npz in sorted((model_dirs[0] / f"fold_{f}" / args.val_subdir).glob("*.npz")):
            jobs.append((f, npz.stem))
    print(f"[oof-tune] {len(jobs)} out-of-fold cases, {len(model_dirs)} member(s): "
          f"{', '.join(m.name for m in model_dirs)}")

    rows, curves = [], []
    for i, (fold, case) in enumerate(jobs, 1):
        probs = None
        for m in model_dirs:
            vdir = m / f"fold_{fold}" / args.val_subdir
            f_npz = vdir / f"{case}.npz"
            if not f_npz.exists():
                raise RuntimeError(f"{case}: missing OOF prediction in {vdir} — "
                                   "members must share the same CV split")
            p = np.load(f_npz)["probabilities"]
            probs = p if probs is None else probs + p
        probs /= len(model_dirs)
        # argmax of the (possibly averaged) softmax IS the baseline for this member set
        seg = probs.argmax(axis=0).astype(np.uint8)
        gt = sitk.GetArrayFromImage(
            sitk.ReadImage(str(gt_dir / f"{case}{args.gt_suffix}.nii.gz"))).astype(np.uint8)
        if seg.shape != gt.shape:
            raise RuntimeError(f"{case}: shape mismatch {seg.shape} vs GT {gt.shape}")
        prob_t = probs[TUMOR].copy()
        del probs
        d0 = baseline_dice(seg, gt)
        curve, n_gt = dice_curve(prob_t, seg, gt)
        # sharpness of the decision: how confident is the tumour prediction?
        pt = prob_t[seg == TUMOR]
        rows.append(dict(case=case, fold=fold, n_gt_tumor=n_gt, n_pred_tumor=int((seg == TUMOR).sum()),
                         dice_argmax=d0, dice_best=float(np.nanmax(curve)),
                         theta_best=float(THETAS[int(np.nanargmax(curve))]),
                         mean_prob_in_pred=float(pt.mean()) if pt.size else np.nan))
        del prob_t
        curves.append(curve)
        print(f"  [{i:2d}/{len(jobs)}] f{fold} {case}  argmax={d0:.4f}  "
              f"best={np.nanmax(curve):.4f} @theta={THETAS[int(np.nanargmax(curve))]:.2f}",
              flush=True)

    curves = np.vstack(curves)
    write_csv(out_dir / "per_case.csv", rows)
    np.savez(out_dir / "oof_curves.npz", thetas=THETAS, curves=curves,
             cases=np.array([r["case"] for r in rows]))

    mean_curve = np.nanmean(curves, axis=0)
    theta_star = float(THETAS[int(np.nanargmax(mean_curve))])
    base = np.array([r["dice_argmax"] for r in rows], float)
    d_arg = float(np.nanmean(base))

    # How flat is the optimum? A broad plateau means theta transfers safely to a
    # different (e.g. ensembled) predictor; a sharp peak would not.
    peak = float(np.nanmax(mean_curve))
    within = THETAS[mean_curve >= peak - 0.005]

    # Robust view at theta*: the mean can be carried by a couple of rescued
    # near-misses, so report the distribution too.
    at_star = curves[:, int(np.nanargmax(mean_curve))]
    delta = at_star - base
    fin = np.isfinite(delta)
    wins = int((delta > 1e-4).sum()); losses = int((delta < -1e-4).sum())
    rescues = int(((base < 0.30) & (at_star > 0.50)).sum())
    q25, q50, q75 = np.nanpercentile(delta[fin], [25, 50, 75])
    # LOO-honest version of theta selection, for comparability with the test-side rule
    loo = np.empty(len(rows))
    for i in range(len(rows)):
        others = np.delete(np.arange(len(rows)), i)
        loo[i] = curves[i, int(np.nanargmax(np.nanmean(curves[others], axis=0)))]

    L = []
    L.append("# Phase 4 — post-hoc tumour threshold fitted OUT-OF-FOLD (training cases)\n")
    L.append(f"members ({len(model_dirs)}): " +
             ", ".join(f"`{m.name}`" for m in model_dirs))
    L.append(f"\n{len(rows)} OOF cases ({len(args.folds)} folds x their own validation split); "
             "every case is predicted only by the fold that did NOT train on it.\n")
    L.append(f"- argmax baseline tumour Dice (OOF): **{d_arg:.4f}**")
    L.append(f"- best global theta: **{theta_star:.2f}** -> tumour Dice **{peak:.4f}** "
             f"({peak - d_arg:+.4f})")
    L.append(f"- leave-one-case-out theta: tumour Dice **{np.nanmean(loo):.4f}** "
             f"({np.nanmean(loo)-d_arg:+.4f})")
    L.append(f"- plateau within 0.005 Dice of the peak: theta in "
             f"[{within.min():.2f}, {within.max():.2f}]")
    L.append(f"- per-case oracle theta: {np.nanmean([r['dice_best'] for r in rows]):.4f} "
             f"({np.nanmean([r['dice_best'] for r in rows]) - d_arg:+.4f}) — unreachable ceiling\n")
    L.append("### Robustness at theta*\n")
    L.append(f"- improved **{wins}** cases, worsened **{losses}**, of {len(rows)}")
    L.append(f"- Δ Dice quartiles: 25% {q25:+.4f} | median **{q50:+.4f}** | 75% {q75:+.4f}")
    L.append(f"- 'rescues' (baseline Dice < 0.30 lifted above 0.50): **{rescues}**")
    L.append(f"- mean predicted-tumour confidence: "
             f"{np.nanmean([r['mean_prob_in_pred'] for r in rows]):.4f} "
             "(lower = flatter softmax = argmax cuts the tumour more conservatively)\n")
    L.append("## OOF threshold sweep\n")
    L.append("| theta | mean tumour Dice | Δ vs argmax |")
    L.append("|---|---|---|")
    for i in range(0, len(THETAS), 5):
        L.append(f"| {THETAS[i]:.2f} | {mean_curve[i]:.4f} | {mean_curve[i]-d_arg:+.4f} |")
    (out_dir / "report.md").write_text("\n".join(L) + "\n")

    pdir = out_dir / "plots"; pdir.mkdir(exist_ok=True)
    plt.figure(figsize=(7, 4.4))
    plt.plot(THETAS, mean_curve, lw=2, label="OOF mean tumour Dice")
    plt.axhline(d_arg, color="k", ls="--", lw=1.2, label="argmax baseline")
    plt.axvline(theta_star, color="crimson", ls=":", lw=1.4,
                label=f"theta* = {theta_star:.2f}")
    plt.xlabel("prob_tumor threshold theta"); plt.ylabel("mean tumour Dice")
    plt.title("Threshold fitted on out-of-fold training predictions")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "oof_sweep.png", dpi=130); plt.close()

    print(f"\nWrote {out_dir}/report.md")
    print("\n".join(L))


if __name__ == "__main__":
    main()
