"""
evaluate_ensemble_uncertainty.py
================================
Evaluate the ENSEMBLE uncertainty maps (scripts/predict_ensemble_uncertainty.py)
against the Median ensemble's own segmentation errors on the ds004 test set.

Signals scored (all pre-reduced scalar maps in <case>_ensmaps.npz):
    entropy_median  total predictive unc. of the deliverable (Median 4-fold)
    lc_median       least confidence of the Median ensemble
    bald_median     Median fold disagreement (epistemic within family)
    entropy_grand   total unc. of the 8-member grand ensemble
    aleatoric       mean per-member entropy   (data/label noise floor)
    epistemic       between-member disagreement (BALD over 8 members)
    intermodel_jsd  Median-vs-ISO spacing disagreement (Jensen-Shannon)   ← NEW
    intermodel_var  Median-vs-ISO spacing disagreement (variance)         ← NEW
    bald_iso        ISO fold disagreement (reference/curiosity)

Reference prediction = Median ensemble argmax (<case>.nii.gz). GT = ds004
labelsTs/<case>_0000.nii.gz, resampled into the crop frame by physical coords.
Metrics (reused verbatim from evaluate_uncertainty.py so the two studies are
directly comparable): AUROC / AUPRC / AUSE(+norm), ECE/MCE, referral Dice.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/evaluate_ensemble_uncertainty.py \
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Reuse the exact metric primitives from the first study.
from evaluate_uncertainty import (  # noqa: E402
    fast_metrics, sparsification_curve, _random_sparsification, ece_mce,
    referral_dice, gt_crop, write_csv, FRAC_GRID,
)

# Report order: Median-family, grand-ensemble decomposition, then the NEW
# between-model signals, then ISO fold disagreement.
SIGNALS = ["entropy_median", "lc_median", "bald_median",
           "entropy_grand", "aleatoric", "epistemic",
           "intermodel_jsd", "intermodel_var", "bald_iso"]


def process_case(case, unc_dir, gt_path, ref_seg_path):
    z = np.load(unc_dir / f"{case}_ensmaps.npz")
    bbox = tuple(int(v) for v in z["bbox"])
    pred = sitk.GetArrayFromImage(sitk.ReadImage(str(ref_seg_path))).astype(np.uint8)
    z0, z1, y0, y1, x0, x1 = bbox
    pred = pred[z0:z1, y0:y1, x0:x1]
    gtc, gt_full = gt_crop(gt_path, ref_seg_path, bbox)
    if gtc.shape != pred.shape:
        raise RuntimeError(f"{case}: gt {gtc.shape} vs pred {pred.shape}")

    err = (pred != gtc).astype(np.uint8)
    err_flat = err.ravel()
    prev = float(err_flat.mean())
    fg_cov = (gtc > 0).sum() / max(1, (gt_full > 0).sum())
    e_oracle = sparsification_curve(err_flat.astype(np.float32), err_flat)
    e_random = _random_sparsification(err_flat)

    rows, spars = [], {}
    for name in SIGNALS:
        if name not in z.files:
            continue
        s = z[name].astype(np.float32)
        if s.shape != pred.shape:
            continue
        auroc, auprc, a_raw, a_norm, e_sig = fast_metrics(s.ravel(), err_flat, e_oracle, e_random)
        spars[name] = e_sig
        rows.append(dict(case=case, signal=name, n_vox=int(err_flat.size),
                         err_prevalence=prev, gt_fg_coverage=float(fg_cov),
                         auroc=auroc, auprc=auprc,
                         auprc_lift=(auprc / prev if prev > 0 else np.nan),
                         ause=a_raw, ause_norm=a_norm))
    spars["_oracle"] = e_oracle; spars["_random"] = e_random

    # calibration from the Median-ensemble confidence (= 1 - lc_median)
    conf = (1.0 - z["lc_median"].astype(np.float32)).ravel()
    ece, mce, rel = ece_mce(conf, (1 - err_flat))

    ref = {
        "epistemic": referral_dice(z["epistemic"].astype(np.float32), pred, gtc)
        if "epistemic" in z.files else None,
        "intermodel_jsd": referral_dice(z["intermodel_jsd"].astype(np.float32), pred, gtc)
        if "intermodel_jsd" in z.files else None,
        "entropy_median": referral_dice(z["entropy_median"].astype(np.float32), pred, gtc),
        "_oracle": referral_dice(err.astype(np.float32), pred, gtc),
        "_random": referral_dice(np.random.default_rng(0).random(pred.shape).astype(np.float32),
                                 pred, gtc),
    }
    return rows, spars, dict(case=case, ece=ece, mce=mce, prev=prev), rel, ref


def aggregate(rows):
    out = []
    for name in SIGNALS:
        rs = [r for r in rows if r["signal"] == name]
        if not rs:
            continue
        rec = dict(signal=name, n_cases=len(rs))
        for k in ["auroc", "auprc", "auprc_lift", "ause", "ause_norm"]:
            v = np.array([r[k] for r in rs], float); v = v[np.isfinite(v)]
            rec[f"{k}_mean"] = float(v.mean()) if v.size else np.nan
            rec[f"{k}_std"] = float(v.std()) if v.size else np.nan
        out.append(rec)
    out.sort(key=lambda r: -(r["auroc_mean"] if np.isfinite(r["auroc_mean"]) else -1))
    return out


def plots(out_dir, agg, mean_spars, ref_mean, cal, rel_xy):
    pdir = out_dir / "plots"; pdir.mkdir(parents=True, exist_ok=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(SIGNALS)))

    plt.figure(figsize=(7.5, 5))
    for c, name in zip(colors, SIGNALS):
        if name in mean_spars:
            plt.plot(FRAC_GRID, mean_spars[name], label=name, lw=1.7, color=c)
    plt.plot(FRAC_GRID, mean_spars["_oracle"], "k--", label="oracle", lw=1.4)
    plt.plot(FRAC_GRID, mean_spars["_random"], color="gray", ls=":", label="random", lw=1.4)
    plt.xlabel("fraction of ROI voxels removed (most-uncertain first)")
    plt.ylabel("error rate among retained voxels")
    plt.title("Sparsification — ensemble uncertainty (test)")
    plt.legend(fontsize=7, ncol=2); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "sparsification.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 4))
    names = [r["signal"] for r in agg]; vals = [r["auroc_mean"] for r in agg]
    errs = [r["auroc_std"] for r in agg]
    plt.bar(names, vals, yerr=errs, capsize=3, color="#4C72B0")
    plt.axhline(0.5, color="gray", ls=":", lw=1)
    plt.ylabel("error-detection AUROC"); plt.ylim(0.4, 1.0)
    plt.title("Ensemble uncertainty signals — error detection")
    plt.xticks(rotation=35, ha="right"); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "auroc_bar.png", dpi=130); plt.close()

    x, y = rel_xy
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k:", label="perfect")
    plt.plot(x, y, "o-", color="#C44E52", label=f"model (ECE={cal['ece_mean']:.3f})")
    plt.xlabel("confidence (Median-ensemble max prob)"); plt.ylabel("accuracy")
    plt.title("Calibration — Median ensemble (test)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(pdir / "reliability.png", dpi=130); plt.close()

    plt.figure(figsize=(7.5, 5))
    for name, style in [("entropy_median", "-"), ("epistemic", "-"),
                        ("intermodel_jsd", "-"), ("_oracle", "--"), ("_random", ":")]:
        if ref_mean.get(name) is not None:
            plt.plot(FRAC_GRID * 100, ref_mean[name], style, label=name.strip("_"), lw=1.8)
    plt.xlabel("% of ROI voxels corrected (most-uncertain first)")
    plt.ylabel("foreground Dice after correction")
    plt.title("Referral — ensemble uncertainty (test)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "referral.png", dpi=130); plt.close()


def build_report(out_dir, run_tag, n, agg, cal, cov):
    L = [f"# Ensemble uncertainty evaluation — {run_tag}", "",
         f"- subset: **test**   cases: **{n}**   (held out from every fold)",
         f"- mean GT-foreground coverage by ROI: **{cov:.4f}**",
         f"- Median-ensemble calibration: **ECE={cal['ece_mean']:.4f}** "
         f"(±{cal['ece_std']:.4f}), MCE={cal['mce_mean']:.4f}",
         f"- mean per-voxel error prevalence in ROI: **{cal['prev_mean']:.4f}**", "",
         "## Signal ranking (mean across cases, best AUROC first)", "",
         "| signal | AUROC | AUPRC | AUPRC lift | AUSE | AUSE_norm |",
         "|---|---|---|---|---|---|"]
    for r in agg:
        L.append("| {s} | {a:.3f}±{sd:.3f} | {p:.3f} | {pl:.1f}× | {u:.4f} | {un:.3f} |".format(
            s=r["signal"], a=r["auroc_mean"], sd=r["auroc_std"], p=r["auprc_mean"],
            pl=r["auprc_lift_mean"], u=r["ause_mean"], un=r["ause_norm_mean"]))
    L += ["", "NEW between-model signals are `intermodel_jsd` / `intermodel_var` "
          "(Median-vs-ISO). `epistemic` = grand-ensemble BALD over the 8 members; "
          "`aleatoric` = mean per-member entropy. Lower AUSE better; AUSE_norm 0=oracle, 1=random."]
    (out_dir / "report.md").write_text("\n".join(L))
    return "\n".join(L)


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
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / unc.parent.name / unc.name
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc.glob("*_ensmaps.npz"))
    if not cases:
        print(f"[WARN] no cases in {unc}"); return
    run_tag = unc.parent.name
    print(f"=== {run_tag} : {len(cases)} test cases ===")

    all_rows, spars_acc, cal_recs, rel_acc, ref_acc, cov = [], {}, [], [], {}, []
    for i, c in enumerate(cases):
        gt_path = Path(args.gt_dir) / f"{c}{args.gt_suffix}.nii.gz"
        ref_seg = unc / f"{c}.nii.gz"
        if not gt_path.exists():
            print(f"  [skip] {c}: no GT {gt_path}"); continue
        rows, spars, cal, rel, ref = process_case(c, unc, gt_path, ref_seg)
        all_rows += rows; cal_recs.append(cal); rel_acc.append(rel)
        cov.append(rows[0]["gt_fg_coverage"] if rows else np.nan)
        for k, v in spars.items():
            spars_acc.setdefault(k, []).append(v)
        for k, v in ref.items():
            if v is not None:
                ref_acc.setdefault(k, []).append(v)
        print(f"  [{i+1}/{len(cases)}] {c}  err={rows[0]['err_prevalence']:.4f} cov={cov[-1]:.3f}")

    write_csv(out / "per_case_metrics.csv", all_rows)
    agg = aggregate(all_rows); write_csv(out / "summary.csv", agg)
    mean_spars = {k: np.mean(v, axis=0) for k, v in spars_acc.items()}
    ref_mean = {k: np.mean(v, axis=0) for k, v in ref_acc.items()}
    accs = np.zeros(15); wts = np.zeros(15)
    for (x, y, w) in rel_acc:
        b = np.clip((x * 15).astype(int), 0, 14)
        for bi, yi, wi in zip(b, y, w):
            accs[bi] += yi * wi; wts[bi] += wi
    rel_x = np.linspace(1/30, 1 - 1/30, 15)
    rel_y = np.divide(accs, wts, out=np.full(15, np.nan), where=wts > 0)
    cal = dict(ece_mean=float(np.mean([r["ece"] for r in cal_recs])),
               ece_std=float(np.std([r["ece"] for r in cal_recs])),
               mce_mean=float(np.mean([r["mce"] for r in cal_recs])),
               prev_mean=float(np.mean([r["prev"] for r in cal_recs])))
    np.savez_compressed(out / "curves.npz", frac=FRAC_GRID,
                        **{f"spars_{k}": v for k, v in mean_spars.items()},
                        **{f"referral_{k}": v for k, v in ref_mean.items()},
                        rel_x=rel_x, rel_y=rel_y)
    plots(out, agg, mean_spars, ref_mean, cal, (rel_x, rel_y))
    report = build_report(out, run_tag, len(cal_recs), agg, cal, float(np.nanmean(cov)))
    print("\n" + report + f"\n\n[written] {out}")


if __name__ == "__main__":
    main()
