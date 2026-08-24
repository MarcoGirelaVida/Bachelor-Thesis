"""
posthoc_panther_metrics.py
==========================
Phase 4 — does the tumour-recall lever survive the PANTHER **surface** metrics?

`posthoc_member_oracle.py` found that "call tumour wherever at least k of the 8
members do" lifts tumour Dice by ~+0.065 at k=1, i.e. by taking the *union* of
every member's tumour prediction. Dice rewards recall, but the challenge also
scores NSD@5mm, HD95 and MASD, and a union rule is exactly the kind of change
that can leave a few stray voxels far from the lesion and wreck a 95th-percentile
distance while Dice barely notices. This script re-scores the same sweep with the
official metric implementation (`scripts/evaluate_panther_metrics.compute_case_metrics`,
the same code path the pipeline's evaluate step uses) so the recommendation is
made on the metrics the thesis actually reports.

Each case is cropped to the union bounding box of GT tumour and every candidate
prediction (+8 voxel margin) before the surface distances are computed — surface
distances are unchanged by a crop that strictly contains both masks, and it keeps
9 variants x 28 cases tractable.

k is selected leave-one-case-out, as everywhere else in Phase 4.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  P=experiments/nnunet/predictions
  bin/pixi run python scripts/analysis/uncertainty/posthoc_panther_metrics.py \
      --member_dirs $P/DS4__nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres__f{0,1,2,3}__best/test \
                    $P/DS4__nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres__f{0,1,2,3}__best/test \
      --tag ckptBEST_preview
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_panther_metrics import compute_case_metrics  # noqa: E402
from evaluate_uncertainty import gt_crop, write_csv  # noqa: E402

TUMOR = 2
N_LABELS = 5
METRICS = ["dice", "nsd5", "hd95", "masd"]


def majority_vote(members):
    counts = np.zeros((N_LABELS,) + members.shape[1:], np.uint8)
    for lab in range(N_LABELS):
        counts[lab] = (members == lab).sum(axis=0)
    return counts.argmax(axis=0).astype(np.uint8), counts


def union_bbox(masks, shape, margin=8):
    """Bounding box containing every mask, padded. Surface distances are
    invariant to such a crop, so this is a pure speed-up."""
    any_m = np.zeros(shape, bool)
    for m in masks:
        any_m |= m
    idx = np.argwhere(any_m)
    if idx.size == 0:
        return (0, 1, 0, 1, 0, 1)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, shape)
    return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member_dirs", nargs="+", default=None)
    ap.add_argument("--unc_dir", default=None,
                    help="ensmaps dir: score the PROBABILITY threshold rule instead of "
                         "the vote rule (uses prob_tumor_median if present, else prob_tumor)")
    ap.add_argument("--oof_model_dirs", nargs="+", default=None,
                    help="nnUNet_results model dir(s): score the probability rule on the "
                         "88 OUT-OF-FOLD training cases (fold_k/validation softmax, averaged "
                         "over the given members). Lets theta be selected on surface metrics "
                         "without ever touching the test set.")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--thetas", type=float, nargs="+",
                    default=[0.05, 0.10, 0.125, 0.20, 0.30, 0.40, 0.50])
    ap.add_argument("--tag", default="member_dirs")
    ap.add_argument("--gt_dir", default=None,
                    help="default: labelsTs, or labelsTr in --oof_model_dirs mode")
    ap.add_argument("--gt_suffix", default="_0000")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    modes = [bool(args.member_dirs), bool(args.unc_dir), bool(args.oof_model_dirs)]
    if sum(modes) != 1:
        raise SystemExit("give exactly one of --member_dirs / --unc_dir / --oof_model_dirs")
    gt_dir = Path(args.gt_dir) if args.gt_dir else (
        PROJECT_ROOT / "experiments/nnunet/nnUNet_raw/Dataset004_PancreasMultilabelCropped2" /
        ("labelsTr" if args.oof_model_dirs else "labelsTs"))
    out_dir = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / \
        f"posthoc_panther__{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.oof_model_dirs:
        oof_dirs = [Path(m) for m in args.oof_model_dirs]
        # case -> the fold that held it out (shared splits across members)
        jobs = []
        for f in args.folds:
            for npz in sorted((oof_dirs[0] / f"fold_{f}" / "validation").glob("*.npz")):
                jobs.append((f, npz.stem))
        cases = [c for _, c in jobs]
        fold_of = dict((c, f) for f, c in jobs)
        variants = ["argmax"] + [f"theta{t:g}" for t in args.thetas]
        ref_label = "argmax"
        print(f"[panther] {len(cases)} OUT-OF-FOLD cases, {len(oof_dirs)} member(s), "
              "probability-threshold rule")
    elif args.unc_dir:
        unc_dir = Path(args.unc_dir)
        cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc_dir.glob("*_ensmaps.npz"))
        variants = ["argmax"] + [f"theta{t:g}" for t in args.thetas]
        ref_label = "argmax"
        print(f"[panther] {len(cases)} cases, probability-threshold rule")
    else:
        mdirs = [Path(m) for m in args.member_dirs]
        M = len(mdirs)
        n_med = M // 2
        cases = sorted(p.name[:-len(".nii.gz")] for p in mdirs[0].glob("*.nii.gz"))
        variants = ["med4"] + [f"votek{k}" for k in range(1, M + 1)]
        ref_label = "med4"
        print(f"[panther] {len(cases)} cases, {M} members")

    rows = []
    for i, case in enumerate(cases, 1):
        if args.oof_model_dirs:
            fold = fold_of[case]
            probs = None
            for m in oof_dirs:
                p_ = np.load(m / f"fold_{fold}" / "validation" / f"{case}.npz")["probabilities"]
                probs = p_ if probs is None else probs + p_
            probs /= len(oof_dirs)
            seg = probs.argmax(axis=0).astype(np.uint8)
            prob_t = probs[TUMOR].copy()
            del probs
            ref = sitk.ReadImage(str(oof_dirs[0] / f"fold_{fold}" / "validation" / f"{case}.nii.gz"))
            sx, sy, sz = ref.GetSpacing()
            shape = seg.shape
            gt = sitk.GetArrayFromImage(sitk.ReadImage(
                str(gt_dir / f"{case}{args.gt_suffix}.nii.gz"))).astype(np.uint8)
            gt_t = gt == TUMOR
            cand = (seg == 1) | (seg == TUMOR)
            preds = {"argmax": seg == TUMOR}
            for t in args.thetas:
                preds[f"theta{t:g}"] = cand & (prob_t > t)
            del prob_t
        elif args.unc_dir:
            z = np.load(unc_dir / f"{case}_ensmaps.npz")
            bbox = tuple(int(v) for v in z["bbox"])
            z0, z1, y0, y1, x0, x1 = bbox
            ref_path = unc_dir / f"{case}.nii.gz"
            ref = sitk.ReadImage(str(ref_path))
            sx, sy, sz = ref.GetSpacing()
            seg = sitk.GetArrayFromImage(ref).astype(np.uint8)[z0:z1, y0:y1, x0:x1]
            gt, _ = gt_crop(gt_dir / f"{case}{args.gt_suffix}.nii.gz", ref_path, bbox)
            key = "prob_tumor_median" if "prob_tumor_median" in z.files else "prob_tumor"
            prob_t = z[key].astype(np.float32)
            shape = seg.shape
            gt_t = gt == TUMOR
            # same rule as posthoc_decision_rules.R1: the pancreas/tumour decision
            # is re-made at `theta`, every other label is left untouched.
            cand = (seg == 1) | (seg == TUMOR)
            preds = {"argmax": seg == TUMOR}
            for t in args.thetas:
                preds[f"theta{t:g}"] = cand & (prob_t > t)
        else:
            segs = np.stack([sitk.GetArrayFromImage(
                sitk.ReadImage(str(d / f"{case}.nii.gz"))).astype(np.uint8) for d in mdirs])
            ref = sitk.ReadImage(str(mdirs[0] / f"{case}.nii.gz"))
            sx, sy, sz = ref.GetSpacing()
            shape = segs.shape[1:]
            gt, _ = gt_crop(gt_dir / f"{case}{args.gt_suffix}.nii.gz",
                            mdirs[0] / f"{case}.nii.gz",
                            (0, shape[0], 0, shape[1], 0, shape[2]))
            gt_t = gt == TUMOR
            med4, _ = majority_vote(segs[:n_med])
            _, counts = majority_vote(segs)
            preds = {"med4": med4 == TUMOR}
            for k in range(1, M + 1):
                preds[f"votek{k}"] = counts[TUMOR] >= k

        bb = union_bbox([gt_t] + list(preds.values()), shape)
        z0, z1, y0, y1, x0, x1 = bb
        g = np.ascontiguousarray(gt_t[z0:z1, y0:y1, x0:x1])

        row = {"case": case}
        for v in variants:
            p = np.ascontiguousarray(preds[v][z0:z1, y0:y1, x0:x1])
            m = compute_case_metrics(g, p, (sx, sy, sz))
            for k in METRICS:
                row[f"{v}_{k}"] = m[k]
        rows.append(row)
        v1 = variants[1]
        print(f"  [{i:2d}/{len(cases)}] {case}  {ref_label} dice={row[ref_label+'_dice']:.3f} "
              f"hd95={row[ref_label+'_hd95']:.1f} | {v1} dice={row[v1+'_dice']:.3f} "
              f"hd95={row[v1+'_hd95']:.1f}", flush=True)

    write_csv(out_dir / "per_case.csv", rows)

    def arr(v, k):
        return np.array([r[f"{v}_{k}"] for r in rows], float)

    L = []
    L.append("# Phase 4 — tumour recall lever under the PANTHER metrics\n")
    if args.unc_dir or args.oof_model_dirs:
        subset = "OUT-OF-FOLD training" if args.oof_model_dirs else "test"
        L.append(f"source: `{args.tag}`, {len(rows)} {subset} cases, probability rule. "
                 "`argmax` = the shipped ensemble decision; `thetaT` re-makes the "
                 "pancreas/tumour decision at prob_tumor > T.\n")
    else:
        L.append(f"source: `{args.tag}`, {len(rows)} test cases, {M} members. "
                 "`med4` = majority vote of the 4 Median folds (the reference model); "
                 "`votek` = call tumour wherever at least k of the members do.\n")
    L.append("| variant | Dice ↑ | NSD@5mm ↑ | HD95 (mm) ↓ | MASD (mm) ↓ |")
    L.append("|---|---|---|---|---|")
    for v in variants:
        L.append(f"| {v} | {np.nanmean(arr(v,'dice')):.4f} | {np.nanmean(arr(v,'nsd5')):.4f} | "
                 f"{np.nanmean(arr(v,'hd95')):.2f} | {np.nanmean(arr(v,'masd')):.2f} |")

    # LOO selection of k on Dice, then read every metric at the selected k
    sweep = variants[1:]
    vt = np.stack([arr(v, "dice") for v in sweep], axis=1)
    picks = []
    for i in range(len(rows)):
        o = np.delete(np.arange(len(rows)), i)
        picks.append(int(np.nanargmax(np.nanmean(vt[o], axis=0))))
    L.append("\n## Leave-one-case-out (setting chosen on Dice using the other cases)\n")
    L.append(f"| metric | {ref_label} baseline | LOO rule | Δ |")
    L.append("|---|---|---|---|")
    for k in METRICS:
        vals = np.array([arr(sweep[picks[i]], k)[i] for i in range(len(rows))])
        b = np.nanmean(arr(ref_label, k))
        L.append(f"| {k} | {b:.4f} | {np.nanmean(vals):.4f} | {np.nanmean(vals)-b:+.4f} |")
    L.append(f"\nsetting picked: {sorted({sweep[p] for p in picks})}\n")

    # median / win-loss on Dice and HD95, since means are fragile at n=28
    best_ins = sweep[int(np.nanargmax(np.nanmean(vt, axis=0)))]
    L.append(f"## Robustness ({best_ins}, the in-sample optimum)\n")
    L.append("| metric | mean Δ | median Δ | improved | worsened |")
    L.append("|---|---|---|---|---|")
    for k in METRICS:
        d = arr(best_ins, k) - arr(ref_label, k)
        d = d[np.isfinite(d)]
        better = (d > 0) if k in ("dice", "nsd5") else (d < 0)
        worse = (d < 0) if k in ("dice", "nsd5") else (d > 0)
        L.append(f"| {k} | {d.mean():+.4f} | {np.median(d):+.4f} | "
                 f"{int(better.sum())} | {int(worse.sum())} |")
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    print(f"\nWrote {out_dir}/report.md")
    print("\n".join(L))


if __name__ == "__main__":
    main()
