"""
evaluate_tumor_uncertainty.py
=============================
Lean, focused test of ONE question (80/20 — we don't replay the full battery):

    Does a TUMOR-SPECIFIC uncertainty map flag TUMOR errors better than the
    generic foreground-reduced uncertainty (`entropy_median`)?

Motivation: every map in the ensemble study was foreground-max-reduced, so tumor
uncertainty could be masked by the (usually larger, easier) pancreas/vessel
uncertainty. Tumor is the clinically decisive, hardest class. The per-class re-run
(`predict_ensemble_uncertainty.py` with per-class output) saves, one-vs-rest per
class: `binent_<cls>` (consensus binary entropy) and `epi_<cls>` (8-member
epistemic variance). Here we score them against the tumor error.

Tumor error = (pred==tumor) XOR (gt==tumor)  — every tumor false-positive and
false-negative voxel. Metrics kept deliberately small:
  • AUROC of tumor-specific vs generic signals at detecting tumor error
  • tumor-only referral Dice (correct most-uncertain first → class-2 Dice)
  • a per-class AUROC table (does uncertainty concentrate where the errors are?)

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/evaluate_tumor_uncertainty.py \
      --unc_dir experiments/nnunet/uncertainty_ensemble/<RUN_TAG>_perclass/test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_uncertainty import (  # noqa: E402
    fast_metrics, sparsification_curve, _random_sparsification, referral_dice,
    gt_crop, write_csv, FRAC_GRID,
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLASSES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}
TUMOR = 2

# Tumor-error detectors to compare: two tumor-specific + two generic (fg-reduced).
TUMOR_SIGNALS = ["binent_tumor", "epi_tumor", "entropy_median", "lc_median"]


def load(case, unc_dir, gt_path):
    z = np.load(unc_dir / f"{case}_ensmaps.npz")
    bbox = tuple(int(v) for v in z["bbox"])
    ref = unc_dir / f"{case}.nii.gz"
    pred = sitk.GetArrayFromImage(sitk.ReadImage(str(ref))).astype(np.uint8)
    z0, z1, y0, y1, x0, x1 = bbox
    pred = pred[z0:z1, y0:y1, x0:x1]
    gtc, _ = gt_crop(gt_path, ref, bbox)
    return z, pred, gtc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unc_dir", required=True)
    ap.add_argument("--gt_dir", default=str(PROJECT_ROOT /
                    "experiments/nnunet/nnUNet_raw/Dataset004_PancreasMultilabelCropped2/labelsTs"))
    ap.add_argument("--gt_suffix", default="_0000")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    unc = Path(args.unc_dir)
    out = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / unc.parent.name / "tumor"
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc.glob("*_ensmaps.npz"))
    cases = [c for c in cases if (Path(args.gt_dir) / f"{c}{args.gt_suffix}.nii.gz").exists()]
    print(f"=== tumor uncertainty : {len(cases)} cases ===")

    rows, perclass_rows = [], []
    ref_tspec, ref_generic, ref_oracle, ref_random = [], [], [], []
    n_tumor_cases = 0
    for i, c in enumerate(cases):
        z, pred, gtc = load(c, unc, Path(args.gt_dir) / f"{c}{args.gt_suffix}.nii.gz")
        tumor_err = ((pred == TUMOR) != (gtc == TUMOR)).astype(np.uint8).ravel()
        has_tumor = (gtc == TUMOR).any() or (pred == TUMOR).any()
        prev = float(tumor_err.mean())
        if tumor_err.sum() == 0:
            print(f"  [{i+1}/{len(cases)}] {c}  no tumor error, skipped from AUROC")
        else:
            n_tumor_cases += 1
            eo = sparsification_curve(tumor_err.astype(np.float32), tumor_err)
            er = _random_sparsification(tumor_err)
            rec = dict(case=c, tumor_err_prev=prev)
            for s in TUMOR_SIGNALS:
                au, ap, _, an, _ = fast_metrics(z[s].astype(np.float32).ravel(), tumor_err, eo, er)
                rec[f"auroc_{s}"] = au; rec[f"auprc_{s}"] = ap
            rows.append(rec)

        # per-class: does binent_<cls> flag class-<cls> error? (concentration check)
        for cls, name in CLASSES.items():
            cerr = ((pred == cls) != (gtc == cls)).astype(np.uint8).ravel()
            if cerr.sum() == 0 or cerr.sum() == cerr.size:
                continue
            eo = sparsification_curve(cerr.astype(np.float32), cerr)
            er = _random_sparsification(cerr)
            au, _, _, _, _ = fast_metrics(z[f"binent_{name}"].astype(np.float32).ravel(), cerr, eo, er)
            au_g, _, _, _, _ = fast_metrics(z["entropy_median"].astype(np.float32).ravel(), cerr, eo, er)
            perclass_rows.append(dict(case=c, cls=name, err_prev=float(cerr.mean()),
                                      auroc_classspecific=au, auroc_generic=au_g))

        # tumor-only referral (class-2 Dice) for the best tumor-specific vs generic
        if has_tumor:
            ref_tspec.append(referral_dice(z["binent_tumor"].astype(np.float32), pred, gtc, fg_classes=(TUMOR,)))
            ref_generic.append(referral_dice(z["entropy_median"].astype(np.float32), pred, gtc, fg_classes=(TUMOR,)))
            ref_oracle.append(referral_dice((((pred == TUMOR) != (gtc == TUMOR)).astype(np.float32)), pred, gtc, fg_classes=(TUMOR,)))
            ref_random.append(referral_dice(np.random.default_rng(0).random(pred.shape).astype(np.float32), pred, gtc, fg_classes=(TUMOR,)))
        print(f"  [{i+1}/{len(cases)}] {c}  tumor_err_prev={prev:.5f}")

    write_csv(out / "per_case_tumor.csv", rows)
    write_csv(out / "per_class_auroc.csv", perclass_rows)

    def agg(key, rs):
        v = np.array([r[key] for r in rs if np.isfinite(r.get(key, np.nan))], float)
        return (v.mean(), v.std()) if v.size else (np.nan, np.nan)

    # ── Report ──────────────────────────────────────────────────────────────────
    L = [f"# Tumor-specific uncertainty — {unc.parent.name}", "",
         f"- cases with tumor error scored: **{n_tumor_cases}/{len(cases)}**",
         f"- mean tumor-error prevalence in ROI: **{agg('tumor_err_prev', rows)[0]:.5f}** "
         f"(vs ~0.017 all-class → tumor errors are rarer & harder)", "",
         "## Detecting TUMOR error — tumor-specific vs generic (mean AUROC ± std)", "",
         "| signal | kind | AUROC (tumor error) |", "|---|---|---|"]
    kind = {"binent_tumor": "tumor-specific (consensus)", "epi_tumor": "tumor-specific (epistemic)",
            "entropy_median": "generic (fg-reduced)", "lc_median": "generic (fg-reduced)"}
    ranked = sorted(TUMOR_SIGNALS, key=lambda s: -agg(f"auroc_{s}", rows)[0])
    for s in ranked:
        a, sd = agg(f"auroc_{s}", rows)
        L.append(f"| `{s}` | {kind[s]} | {a:.3f} ± {sd:.3f} |")
    bt = agg("auroc_binent_tumor", rows)[0]; gen = agg("auroc_entropy_median", rows)[0]
    L += ["", f"**Δ (tumor-specific − generic) = {bt-gen:+.3f} AUROC.** "
          + ("Tumor-specific wins → the fg-reduced map was masking tumor uncertainty."
             if bt > gen else
             "No gain → pancreas/tumor confusion already lights up the generic map."), "",
          "## Per-class error detection: class-specific vs generic entropy", "",
          "| class | err prev | AUROC class-specific | AUROC generic |", "|---|---|---|---|"]
    for cls, name in CLASSES.items():
        rs = [r for r in perclass_rows if r["cls"] == name]
        if not rs:
            continue
        L.append(f"| {name} | {agg('err_prev', rs)[0]:.5f} | "
                 f"{agg('auroc_classspecific', rs)[0]:.3f} | {agg('auroc_generic', rs)[0]:.3f} |")
    L += ["", "Class-specific = `binent_<class>`; generic = `entropy_median` (same map for every class)."]
    (out / "report.md").write_text("\n".join(L))

    # ── Plots: tumor-error AUROC bar + tumor referral Dice ───────────────────────
    pdir = out / "plots"; pdir.mkdir(exist_ok=True)
    plt.figure(figsize=(6.5, 4))
    vals = [agg(f"auroc_{s}", rows)[0] for s in ranked]
    errs = [agg(f"auroc_{s}", rows)[1] for s in ranked]
    cols = ["#C44E52" if "tumor" in s else "#4C72B0" for s in ranked]
    plt.bar(range(len(ranked)), vals, yerr=errs, capsize=3, color=cols)
    plt.xticks(range(len(ranked)), ranked, rotation=20, ha="right")
    plt.axhline(0.5, color="gray", ls=":", lw=1); plt.ylim(0.4, 1.0)
    plt.ylabel("AUROC (tumor error)")
    plt.title("Tumor-error detection: tumor-specific (red) vs generic (blue)")
    plt.tight_layout(); plt.savefig(pdir / "tumor_auroc.png", dpi=130); plt.close()

    if ref_tspec:
        rt = np.mean(ref_tspec, 0); rg = np.mean(ref_generic, 0)
        ro = np.mean(ref_oracle, 0); rr = np.mean(ref_random, 0)
        plt.figure(figsize=(7.5, 5))
        plt.plot(FRAC_GRID * 100, rt, "-", lw=2, color="#C44E52", label="tumor-specific (binent_tumor)")
        plt.plot(FRAC_GRID * 100, rg, "-", lw=1.8, color="#4C72B0", label="generic (entropy_median)")
        plt.plot(FRAC_GRID * 100, ro, "k--", lw=1.4, label="oracle")
        plt.plot(FRAC_GRID * 100, rr, ":", color="gray", lw=1.4, label="random")
        plt.xlabel("% of ROI voxels corrected (most-uncertain first)")
        plt.ylabel("TUMOR Dice after correction")
        plt.title("Tumor referral — targeting tumor uncertainty vs generic")
        plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(pdir / "tumor_referral.png", dpi=130); plt.close()
        np.savez_compressed(out / "curves.npz", frac=FRAC_GRID,
                            ref_tumor_specific=rt, ref_generic=rg, ref_oracle=ro, ref_random=rr)

    print("\n" + "\n".join(L) + f"\n\n[written] {out}")


if __name__ == "__main__":
    main()
