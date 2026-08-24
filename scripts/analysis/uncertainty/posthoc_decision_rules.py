"""
posthoc_decision_rules.py
=========================
Phase 4 / Thread A-adjacent — **where the error actually is, and can a post-hoc
decision rule move it?**

Context from the gate experiment (posthoc_family_oracle.py): 87% of the Median
ensemble's ROI error is error the ISO ensemble makes too, so per-voxel family
switching is dead. And the ensemble predicts ~1 tumour component per case, so
component-level false-positive filtering has no target either. What is left is
the *decision rule*: the argmax is one operating point on the ensemble's
probabilities, and Phase 3 showed tumour errors are pancreas<->tumour
confusions. This script asks whether re-deciding that boundary a posteriori,
optionally gated on uncertainty, buys anything.

Part 1 — error anatomy
    * lesion-level detection (TP/FP/FN components, tumour)
    * confusion breakdown of tumour error (missed-to-what / spurious-from-what)
    * error mass vs physical distance to the predicted-segmentation boundary.
      If nearly all error sits within ~2 mm of a boundary it is extent/partial-
      volume jitter and no re-decision or re-inference will move much; if a
      large share is interior, something structural is wrong and is worth
      chasing.

Part 2 — post-hoc decision rules on the tumour/pancreas boundary
    R0  argmax (the shipped baseline)
    R1  global re-threshold: pancreas -> tumour where prob_tumor > theta,
        tumour -> pancreas where prob_tumor < theta
    R2  uncertainty-gated re-threshold: R1, but only applied inside the top-q
        most-uncertain voxels (by entropy_median) — confident regions are left
        alone, which is the "only edit what you are unsure about" principle the
        referral study supports.
    Thresholds are chosen **leave-one-case-out**, so the reported Dice is an
    honest held-out number and not a fit to the 28 test cases.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/posthoc_decision_rules.py \
      --unc_dir experiments/nnunet/uncertainty_ensemble/Dataset004_PancreasMultilabelCropped2__MEDIANvsISO__checkpoint_final_perclass/test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_uncertainty import gt_crop, write_csv  # noqa: E402

CLASSES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}
PANCREAS, TUMOR = 1, 2

# prob_tumor thresholds. The argmax operating point is implicit, so the grid
# straddles it widely: low theta grows the tumour into pancreas, high shrinks it.
THETAS = np.round(np.arange(0.05, 0.96, 0.025), 4)
# uncertainty gate: fraction of most-uncertain ROI voxels the rule may edit.
QUANTS = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 1.0])
# distance bins for the error-anatomy profile (mm)
DIST_BINS = np.array([0, 1, 2, 3, 5, 8, 12, 20, np.inf])


def dice(pred, gt, c):
    g = gt == c
    ng = int(g.sum())
    if ng == 0:
        return np.nan
    p = pred == c
    return 2.0 * int((p & g).sum()) / (int(p.sum()) + ng)


def mean_fg_dice(pred, gt):
    return float(np.nanmean([dice(pred, gt, c) for c in CLASSES]))


def boundary_distance(seg, spacing_zyx):
    """Physical distance (mm) from every voxel to the nearest surface of the
    predicted segmentation — i.e. to the nearest voxel whose 6-neighbourhood
    contains a different label. Errors concentrated at distance ~0 are boundary
    jitter; errors far from any boundary are structural."""
    b = np.zeros(seg.shape, bool)
    for ax in range(3):
        d = np.diff(seg, axis=ax) != 0
        sl_lo = [slice(None)] * 3
        sl_hi = [slice(None)] * 3
        sl_lo[ax] = slice(0, -1)
        sl_hi[ax] = slice(1, None)
        b[tuple(sl_lo)] |= d
        b[tuple(sl_hi)] |= d
    if not b.any():
        return np.full(seg.shape, np.inf, np.float32)
    return ndi.distance_transform_edt(~b, sampling=spacing_zyx).astype(np.float32)


def apply_rule(med, prob_t, theta, gate=None):
    """Re-decide the pancreas/tumour boundary at prob_tumor threshold `theta`.
    `gate` (bool mask) restricts where the rule may act."""
    out = med.copy()
    grow = (med == PANCREAS) & (prob_t > theta)
    shrink = (med == TUMOR) & (prob_t < theta)
    if gate is not None:
        grow &= gate
        shrink &= gate
    out[grow] = TUMOR
    out[shrink] = PANCREAS
    return out


def lesion_stats(pred, gt):
    """Component-level tumour detection: a predicted component counts as TP if it
    overlaps any GT tumour voxel; a GT component is FN if no predicted tumour
    voxel lands on it."""
    lab, n = ndi.label(pred == TUMOR)
    tp = fp = 0
    for i in range(1, n + 1):
        if (gt[lab == i] == TUMOR).any():
            tp += 1
        else:
            fp += 1
    glab, gn = ndi.label(gt == TUMOR)
    fn = sum(1 for i in range(1, gn + 1) if not (pred[glab == i] == TUMOR).any())
    return dict(n_pred_comp=n, n_gt_comp=gn, les_tp=tp, les_fp=fp, les_fn=fn)


def process_case(case, unc_dir, gt_dir, gt_suffix):
    z = np.load(unc_dir / f"{case}_ensmaps.npz")
    bbox = tuple(int(v) for v in z["bbox"])
    z0, z1, y0, y1, x0, x1 = bbox
    ref_path = unc_dir / f"{case}.nii.gz"
    ref_img = sitk.ReadImage(str(ref_path))
    sx, sy, sz = ref_img.GetSpacing()
    spacing_zyx = (sz, sy, sx)

    med = sitk.GetArrayFromImage(ref_img).astype(np.uint8)[z0:z1, y0:y1, x0:x1]
    gt, _ = gt_crop(gt_dir / f"{case}{gt_suffix}.nii.gz", ref_path, bbox)
    # `med` is the Median-family argmax, so re-threshold the Median family's own
    # tumour probability when the run saved it; `prob_tumor` is the 8-member grand
    # mean and mixing it with a Median argmax adds the ISO family's low-probability
    # tails, which is what inflated HD95 at small theta.
    prob_key = "prob_tumor_median" if "prob_tumor_median" in z.files else "prob_tumor"
    prob_t = z[prob_key].astype(np.float32)
    unc = z["entropy_median"].astype(np.float32)

    # ── Part 1: error anatomy ──────────────────────────────────────────────────
    err = med != gt
    dist = boundary_distance(med, spacing_zyx)
    de = dist[err]
    hist = np.histogram(de, bins=DIST_BINS)[0].astype(float)
    hist = hist / max(1.0, hist.sum())

    tum_err = err & ((med == TUMOR) | (gt == TUMOR))
    n_te = int(tum_err.sum())
    # of the GT-tumour voxels we missed, what did we call them instead?
    miss = (gt == TUMOR) & (med != TUMOR)
    spur = (med == TUMOR) & (gt != TUMOR)
    row = dict(
        case=case,
        dice_tumor=dice(med, gt, TUMOR), dice_mean_fg=mean_fg_dice(med, gt),
        err_frac=float(err.mean()),
        tum_err_frac_of_err=float(n_te / max(1, int(err.sum()))),
        miss_vox=int(miss.sum()), spur_vox=int(spur.sum()),
        miss_to_pancreas=float((med[miss] == PANCREAS).mean()) if miss.any() else np.nan,
        miss_to_bg=float((med[miss] == 0).mean()) if miss.any() else np.nan,
        spur_from_pancreas=float((gt[spur] == PANCREAS).mean()) if spur.any() else np.nan,
        spur_from_bg=float((gt[spur] == 0).mean()) if spur.any() else np.nan,
    )
    row.update(lesion_stats(med, gt))
    for i in range(len(DIST_BINS) - 1):
        lo, hi = DIST_BINS[i], DIST_BINS[i + 1]
        row[f"err_d_{lo:g}_{hi:g}"] = hist[i]

    # ── Part 2: rule sweeps ────────────────────────────────────────────────────
    # R1: global threshold, one Dice per theta
    r1_t = np.array([dice(apply_rule(med, prob_t, th), gt, TUMOR) for th in THETAS])
    r1_m = np.array([mean_fg_dice(apply_rule(med, prob_t, th), gt) for th in THETAS])
    # R2: uncertainty-gated, [len(QUANTS), len(THETAS)]
    flat = unc.ravel()
    r2_t = np.zeros((len(QUANTS), len(THETAS)))
    r2_m = np.zeros_like(r2_t)
    for qi, q in enumerate(QUANTS):
        gate = None if q >= 1.0 else (unc >= np.quantile(flat, 1.0 - q))
        for ti, th in enumerate(THETAS):
            s = apply_rule(med, prob_t, th, gate)
            r2_t[qi, ti] = dice(s, gt, TUMOR)
            r2_m[qi, ti] = mean_fg_dice(s, gt)
    return row, r1_t, r1_m, r2_t, r2_m


def loo_score(grid):
    """Leave-one-case-out evaluation of a hyper-parameter grid.
    `grid` is [n_cases, ...]; for each held-out case, pick the setting that
    maximises the mean over the OTHER cases and report that case's score."""
    n = grid.shape[0]
    flat = grid.reshape(n, -1)
    out = np.empty(n)
    picks = np.empty(n, int)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        best = int(np.nanargmax(np.nanmean(flat[others], axis=0)))
        out[i] = flat[i, best]
        picks[i] = best
    return out, picks


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unc_dir", required=True)
    ap.add_argument("--gt_dir", default=str(PROJECT_ROOT / "experiments/nnunet/nnUNet_raw"
                                            / "Dataset004_PancreasMultilabelCropped2/labelsTs"))
    ap.add_argument("--gt_suffix", default="_0000")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    unc_dir = Path(args.unc_dir)
    gt_dir = Path(args.gt_dir)
    out_dir = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / \
        f"posthoc_decision_rules__{unc_dir.parent.name}__{unc_dir.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc_dir.glob("*_ensmaps.npz"))
    print(f"[posthoc-rules] {len(cases)} cases from {unc_dir}")

    rows, R1T, R1M, R2T, R2M = [], [], [], [], []
    for i, c in enumerate(cases, 1):
        r, a, b, cc, d = process_case(c, unc_dir, gt_dir, args.gt_suffix)
        rows.append(r); R1T.append(a); R1M.append(b); R2T.append(cc); R2M.append(d)
        print(f"  [{i:2d}/{len(cases)}] {c}  tumDice={r['dice_tumor']:.4f}  "
              f"best-theta tumDice={np.nanmax(a):.4f}  "
              f"err@<1mm={r['err_d_0_1']:.3f}", flush=True)

    R1T = np.vstack(R1T); R1M = np.vstack(R1M)
    R2T = np.stack(R2T); R2M = np.stack(R2M)
    write_csv(out_dir / "per_case.csv", rows)
    np.savez(out_dir / "sweeps.npz", thetas=THETAS, quants=QUANTS,
             r1_tumor=R1T, r1_meanfg=R1M, r2_tumor=R2T, r2_meanfg=R2M)

    base_t = np.array([r["dice_tumor"] for r in rows])
    base_m = np.array([r["dice_mean_fg"] for r in rows])
    loo_r1_t, p1 = loo_score(R1T)
    loo_r1_m, _ = loo_score(R1M)
    loo_r2_t, p2 = loo_score(R2T)
    loo_r2_m, _ = loo_score(R2M)
    # in-sample (oracle over hyper-parameters) for reference
    ins_r1_t = np.nanmean(R1T, axis=0).max()
    ins_r2_t = np.nanmean(R2T.reshape(len(cases), -1), axis=0).max()
    # per-case oracle theta = the unreachable ceiling of this rule family
    orc_r1_t = np.nanmax(R1T, axis=1)
    orc_r2_t = np.nanmax(R2T.reshape(len(cases), -1), axis=1)

    th_star = THETAS[int(np.nanargmax(np.nanmean(R1T, axis=0)))]
    qi, ti = np.unravel_index(int(np.nanargmax(np.nanmean(R2T, axis=0))), R2T.shape[1:])

    L = []
    L.append("# Phase 4 — error anatomy & post-hoc decision rules (test)\n")
    L.append(f"source: `{unc_dir}`  ({len(cases)} cases)\n")

    L.append("## Part 1 — where the error is\n")
    tot = {k: sum(r[k] for r in rows) for k in
           ["les_tp", "les_fp", "les_fn", "n_pred_comp", "n_gt_comp", "miss_vox", "spur_vox"]}
    L.append(f"Lesion-level tumour detection: **TP {tot['les_tp']}, FP {tot['les_fp']}, "
             f"FN {tot['les_fn']}** over {tot['n_gt_comp']} GT components and "
             f"{tot['n_pred_comp']} predicted components "
             f"({tot['n_pred_comp']/len(cases):.2f} predicted components per case — "
             "the ensemble is effectively island-free, so there is nothing for a "
             "component-level uncertainty filter to remove).\n")
    L.append(f"Tumour voxel error splits into **{tot['miss_vox']} missed** "
             f"(GT tumour called something else) and **{tot['spur_vox']} spurious** "
             f"(tumour where GT is not).\n")
    L.append("| tumour error direction | -> / from pancreas | -> / from background |")
    L.append("|---|---|---|")
    L.append(f"| missed GT tumour | {np.nanmean([r['miss_to_pancreas'] for r in rows]):.3f} | "
             f"{np.nanmean([r['miss_to_bg'] for r in rows]):.3f} |")
    L.append(f"| spurious tumour | {np.nanmean([r['spur_from_pancreas'] for r in rows]):.3f} | "
             f"{np.nanmean([r['spur_from_bg'] for r in rows]):.3f} |")

    L.append("\n### Error mass vs distance to the predicted boundary\n")
    L.append("| distance (mm) | share of all ROI error |")
    L.append("|---|---|")
    cum = 0.0
    for i in range(len(DIST_BINS) - 1):
        lo, hi = DIST_BINS[i], DIST_BINS[i + 1]
        v = np.mean([r[f"err_d_{lo:g}_{hi:g}"] for r in rows])
        cum += v
        L.append(f"| {lo:g} - {hi:g} | {v:.3f}  (cum {cum:.3f}) |")

    L.append("\n## Part 2 — post-hoc decision rules (tumour Dice)\n")
    L.append("All rule numbers are **leave-one-case-out**: the threshold is fitted on the "
             "other 27 cases and applied to the held-out one.\n")
    L.append("| rule | tumour Dice | Δ | mean fg Dice | Δ |")
    L.append("|---|---|---|---|---|")
    L.append(f"| R0 argmax (baseline) | {base_t.mean():.4f} | — | {base_m.mean():.4f} | — |")
    L.append(f"| R1 global prob_tumor threshold | {loo_r1_t.mean():.4f} | "
             f"{loo_r1_t.mean()-base_t.mean():+.4f} | {loo_r1_m.mean():.4f} | "
             f"{loo_r1_m.mean()-base_m.mean():+.4f} |")
    L.append(f"| R2 uncertainty-gated threshold | {loo_r2_t.mean():.4f} | "
             f"{loo_r2_t.mean()-base_t.mean():+.4f} | {loo_r2_m.mean():.4f} | "
             f"{loo_r2_m.mean()-base_m.mean():+.4f} |")
    L.append(f"| *R1 per-case ORACLE theta* | *{orc_r1_t.mean():.4f}* | "
             f"*{orc_r1_t.mean()-base_t.mean():+.4f}* | — | — |")
    L.append(f"| *R2 per-case ORACLE (theta,q)* | *{orc_r2_t.mean():.4f}* | "
             f"*{orc_r2_t.mean()-base_t.mean():+.4f}* | — | — |")
    L.append(f"\nBest global settings (in-sample): R1 theta = {th_star:.3f} "
             f"(tumour Dice {ins_r1_t:.4f}); R2 theta = {THETAS[ti]:.3f}, "
             f"gate q = {QUANTS[qi]*100:g}% most-uncertain (tumour Dice {ins_r2_t:.4f}).\n")
    L.append(f"LOO threshold stability: R1 picked {len(set(p1.tolist()))} distinct theta "
             f"across the 28 folds; R2 picked {len(set(p2.tolist()))} distinct settings.\n")

    L.append("\n### R1 threshold sweep (mean over cases)\n")
    L.append("| theta | tumour Dice | mean fg Dice |")
    L.append("|---|---|---|")
    mt = np.nanmean(R1T, axis=0); mm = np.nanmean(R1M, axis=0)
    for i in range(0, len(THETAS), 2):
        L.append(f"| {THETAS[i]:.3f} | {mt[i]:.4f} | {mm[i]:.4f} |")

    (out_dir / "report.md").write_text("\n".join(L) + "\n")

    pdir = out_dir / "plots"; pdir.mkdir(exist_ok=True)
    plt.figure(figsize=(7, 4.6))
    plt.plot(THETAS, mt, "o-", lw=1.8, label="R1 global threshold")
    for qi_ in range(len(QUANTS)):
        plt.plot(THETAS, np.nanmean(R2T[:, qi_], axis=0), lw=1.1, alpha=.75,
                 label=f"R2 gate q={QUANTS[qi_]*100:g}%")
    plt.axhline(base_t.mean(), color="k", ls="--", lw=1.3, label="argmax baseline")
    plt.xlabel("prob_tumor threshold theta"); plt.ylabel("mean tumour Dice")
    plt.title("Post-hoc pancreas/tumour re-thresholding (test)")
    plt.legend(fontsize=7, ncol=2); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "threshold_sweep.png", dpi=130); plt.close()

    centers = ["<1", "1-2", "2-3", "3-5", "5-8", "8-12", "12-20", ">20"]
    vals = [np.mean([r[f"err_d_{DIST_BINS[i]:g}_{DIST_BINS[i+1]:g}"] for r in rows])
            for i in range(len(DIST_BINS) - 1)]
    plt.figure(figsize=(6.6, 4))
    plt.bar(centers, vals, color="#4C72B0")
    plt.xlabel("distance from predicted boundary (mm)")
    plt.ylabel("share of ROI error")
    plt.title("Is the error boundary jitter or structural? (test)")
    plt.grid(alpha=.3, axis="y"); plt.tight_layout()
    plt.savefig(pdir / "error_distance.png", dpi=130); plt.close()

    print(f"\nWrote {out_dir}/report.md")
    print("\n".join(L))


if __name__ == "__main__":
    main()
