"""
posthoc_family_oracle.py
========================
Phase 4 / Thread B — **gate experiment**.

Question: can a *per-voxel* choice between the Median-spacing ensemble and the
ISO-spacing ensemble improve the segmentation a posteriori?

The case-level version of this idea (route a whole case to Median or ISO by its
anisotropy) was already ruled out — oracle ceiling only +0.011 mean fg Dice.
Phase 4 asks the finer per-voxel version, so before spending GPU on an
out-of-fold re-run over the 88 training cases we measure the **oracle ceiling**:
at every voxel, pick (using the ground truth) whichever family is correct. That
is unreachable in deployment, but it upper-bounds *every* deployable selector.
If the ceiling is small, the whole thread is dead for the cost of one CPU job.

What is measured, per test case, inside the saved ROI (Median predicted-fg bbox
+ margin 32, the same frame the uncertainty maps live in):

  1. Dice of Median alone, ISO alone, and the GT-selected per-voxel ORACLE mix.
  2. A **switch-budget curve**: allow the oracle to overrule Median only at the
     top-k% most-uncertain voxels (ranked by `entropy_median`, the shipped
     signal). k=100% is the full ceiling. Compared against the *referral*
     ceiling (replace those voxels by GT outright), which bounds any post-hoc
     method that only edits uncertain voxels.
  3. Uncertainty-decile table: within each decile of `entropy_median`, how often
     is Median right / ISO right / both right / both wrong, and how often do the
     two families disagree at all. This is the kickoff question "on the most
     uncertain voxels, does Median or ISO give the correct label more often?".
  4. One **deployable** rule that is computable from the artifacts we already
     have: switch to ISO where the families disagree AND the Median ensemble's
     own fold disagreement `bald_median` exceeds a threshold (i.e. Median admits
     it is unsure, so defer to the other spacing). The threshold is chosen
     leave-one-case-out so the reported Dice is honest.

     NB the *symmetric* rule ("pick the lower-entropy family") is NOT computable:
     the npz saves `bald_iso` but not the mean per-fold ISO entropy, so
     H(iso_mean) cannot be reconstructed. Adding `entropy_iso`/`lc_iso` is a
     requirement for any re-run.

  5. Case anisotropy (z / mean in-plane spacing) so the ceiling can be sliced by
     the same criterion the case-level router used.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/posthoc_family_oracle.py \
      --unc_dir experiments/nnunet/uncertainty_ensemble/Dataset004_PancreasMultilabelCropped2__MEDIANvsISO__checkpoint_final_perclass/test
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
from evaluate_uncertainty import gt_crop, write_csv  # noqa: E402

CLASSES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}
# Switch budgets: fraction of the most-uncertain ROI voxels the post-hoc method
# is allowed to touch. Dense at the low end — that is the clinically plausible
# regime (the referral study used 1-10%).
BUDGETS = np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0])
N_DECILES = 10


# ── metrics ─────────────────────────────────────────────────────────────────────
def dice_per_class(pred, gt):
    """Per-class Dice; NaN for classes absent from the GT (nnU-Net convention —
    an empty-GT class would otherwise contribute a hard 0 or 1 and dominate)."""
    out = {}
    for c, name in CLASSES.items():
        g = gt == c
        ng = int(g.sum())
        if ng == 0:
            out[name] = np.nan
            continue
        p = pred == c
        np_ = int(p.sum())
        inter = int((p & g).sum())
        out[name] = 2.0 * inter / (np_ + ng) if (np_ + ng) > 0 else np.nan
    out["mean_fg"] = float(np.nanmean([out[n] for n in CLASSES.values()]))
    return out


def budget_curves(unc, med, iso, gt):
    """Dice(mean fg) vs switch budget, for the oracle family-mix and for the
    referral ceiling (uncertain voxels replaced by GT).

    Both operate on the SAME voxel ranking (most uncertain first), so the gap
    between them is exactly "how much of the recoverable error lives in a
    Median/ISO disagreement" — the quantity that decides whether a per-voxel
    router is worth building."""
    order = np.argsort(-unc.ravel(), kind="stable")
    n = order.size
    med_f = med.ravel()
    iso_f = iso.ravel()
    gt_f = gt.ravel()
    # voxels the oracle mix would actually flip: Median wrong, ISO right
    flip = (med_f != gt_f) & (iso_f == gt_f)
    # voxels referral would fix: Median wrong (whatever ISO says)
    wrong = med_f != gt_f

    rows_mix, rows_ref = [], []
    for b in BUDGETS:
        k = int(round(b * n))
        sel = order[:k]
        mask = np.zeros(n, bool)
        mask[sel] = True

        mix = med_f.copy()
        m = mask & flip
        mix[m] = iso_f[m]
        rows_mix.append(dice_per_class(mix.reshape(med.shape), gt)["mean_fg"])

        ref = med_f.copy()
        r = mask & wrong
        ref[r] = gt_f[r]
        rows_ref.append(dice_per_class(ref.reshape(med.shape), gt)["mean_fg"])
    return np.array(rows_mix), np.array(rows_ref)


def decile_table(unc, med, iso, gt):
    """Per-uncertainty-decile correctness breakdown of the two families."""
    u = unc.ravel()
    order = np.argsort(u, kind="stable")          # ascending: decile 0 = most confident
    n = order.size
    cm = (med.ravel() == gt.ravel())
    ci = (iso.ravel() == gt.ravel())
    dis = (med.ravel() != iso.ravel())
    edges = np.linspace(0, n, N_DECILES + 1).astype(int)
    rows = []
    for d in range(N_DECILES):
        idx = order[edges[d]:edges[d + 1]]
        a, b, s = cm[idx], ci[idx], dis[idx]
        rows.append(dict(
            decile=d, n=idx.size,
            med_correct=float(a.mean()), iso_correct=float(b.mean()),
            both_correct=float((a & b).mean()), both_wrong=float((~a & ~b).mean()),
            med_only=float((a & ~b).mean()), iso_only=float((~a & b).mean()),
            disagree=float(s.mean()),
        ))
    return rows


def deployable_switch(bald, med, iso, gt, taus):
    """Dice(mean fg) of 'switch to ISO where the families disagree and
    bald_median > tau', evaluated on a grid of thresholds. Returns one Dice per
    tau so the caller can pick tau leave-one-case-out."""
    dis = med != iso
    out = []
    for t in taus:
        sw = dis & (bald > t)
        s = med.copy()
        s[sw] = iso[sw]
        out.append(dice_per_class(s, gt)["mean_fg"])
    return np.array(out)


# ── per-case driver ─────────────────────────────────────────────────────────────
def process_case(case, unc_dir, gt_dir, gt_suffix, taus):
    z = np.load(unc_dir / f"{case}_ensmaps.npz")
    bbox = tuple(int(v) for v in z["bbox"])
    z0, z1, y0, y1, x0, x1 = bbox

    ref_path = unc_dir / f"{case}.nii.gz"
    ref_img = sitk.ReadImage(str(ref_path))
    sx, sy, sz = ref_img.GetSpacing()                      # SimpleITK: (x, y, z)
    aniso = sz / (0.5 * (sx + sy))

    med = sitk.GetArrayFromImage(ref_img).astype(np.uint8)[z0:z1, y0:y1, x0:x1]
    iso = sitk.GetArrayFromImage(
        sitk.ReadImage(str(unc_dir / f"{case}_iso.nii.gz"))).astype(np.uint8)[z0:z1, y0:y1, x0:x1]
    gtc, gt_full = gt_crop(gt_dir / f"{case}{gt_suffix}.nii.gz", ref_path, bbox)
    if not (med.shape == iso.shape == gtc.shape):
        raise RuntimeError(f"{case}: shape mismatch {med.shape} {iso.shape} {gtc.shape}")

    unc = z["entropy_median"].astype(np.float32)
    bald = z["bald_median"].astype(np.float32)

    d_med = dice_per_class(med, gtc)
    d_iso = dice_per_class(iso, gtc)
    # full oracle mix = budget 1.0
    mix = np.where((med != gtc) & (iso == gtc), iso, med)
    d_mix = dice_per_class(mix, gtc)

    curve_mix, curve_ref = budget_curves(unc, med, iso, gtc)
    dec = decile_table(unc, med, iso, gtc)
    dep = deployable_switch(bald, med, iso, gtc, taus)

    cm = med == gtc
    ci = iso == gtc
    row = dict(
        case=case, aniso=aniso, n_vox=int(med.size),
        gt_fg_coverage=float((gtc > 0).sum() / max(1, (gt_full > 0).sum())),
        disagree_frac=float((med != iso).mean()),
        err_med=float((~cm).mean()), err_iso=float((~ci).mean()),
        recoverable_frac=float(((~cm) & ci).mean()),     # Median wrong, ISO right
        lost_frac=float((cm & (~ci)).mean()),            # Median right, ISO wrong
        both_wrong_frac=float(((~cm) & (~ci)).mean()),
    )
    for tag, d in (("med", d_med), ("iso", d_iso), ("oracle", d_mix)):
        for k, v in d.items():
            row[f"dice_{tag}_{k}"] = v
    return row, curve_mix, curve_ref, dec, dep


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
        f"posthoc_family_oracle__{unc_dir.parent.name}__{unc_dir.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc_dir.glob("*_ensmaps.npz"))
    print(f"[posthoc-oracle] {len(cases)} cases from {unc_dir}")
    taus = np.concatenate([[-1.0], np.linspace(0.0, 0.5, 51)])

    rows, curves_mix, curves_ref, decs, deps = [], [], [], [], []
    for i, c in enumerate(cases, 1):
        r, cm_, cr_, dec, dep = process_case(c, unc_dir, gt_dir, args.gt_suffix, taus)
        rows.append(r); curves_mix.append(cm_); curves_ref.append(cr_)
        decs.append(dec); deps.append(dep)
        print(f"  [{i:2d}/{len(cases)}] {c}  aniso={r['aniso']:.2f}  "
              f"med={r['dice_med_mean_fg']:.4f} iso={r['dice_iso_mean_fg']:.4f} "
              f"oracle={r['dice_oracle_mean_fg']:.4f}  "
              f"disagree={r['disagree_frac']:.4f}", flush=True)

    curves_mix = np.vstack(curves_mix); curves_ref = np.vstack(curves_ref)
    deps = np.vstack(deps)
    write_csv(out_dir / "per_case.csv", rows)

    # ── aggregate decile table (voxel-count weighted across cases) ──────────────
    keys = ["med_correct", "iso_correct", "both_correct", "both_wrong",
            "med_only", "iso_only", "disagree"]
    dec_rows = []
    for d in range(N_DECILES):
        w = np.array([c[d]["n"] for c in decs], float)
        rec = dict(decile=d, n_vox=int(w.sum()))
        for k in keys:
            v = np.array([c[d][k] for c in decs], float)
            rec[k] = float((v * w).sum() / w.sum())
        dec_rows.append(rec)
    write_csv(out_dir / "decile_table.csv", dec_rows)

    # ── leave-one-case-out threshold selection for the deployable rule ──────────
    n = len(cases)
    loo = []
    for i in range(n):
        others = np.delete(np.arange(n), i)
        best = int(np.nanargmax(np.nanmean(deps[others], axis=0)))
        loo.append(deps[i, best])
    loo = np.array(loo)
    best_global = int(np.nanargmax(np.nanmean(deps, axis=0)))

    d_med = np.array([r["dice_med_mean_fg"] for r in rows])
    d_iso = np.array([r["dice_iso_mean_fg"] for r in rows])
    d_or = np.array([r["dice_oracle_mean_fg"] for r in rows])

    # ── report ─────────────────────────────────────────────────────────────────
    L = []
    L.append("# Phase 4 gate — per-voxel Median-vs-ISO oracle ceiling\n")
    L.append(f"source: `{unc_dir}`  ({n} cases)\n")
    L.append("## Headline (mean fg Dice inside the ROI)\n")
    L.append("| model | mean fg Dice | Δ vs Median |")
    L.append("|---|---|---|")
    L.append(f"| Median 4-fold ensemble | {d_med.mean():.4f} | — |")
    L.append(f"| ISO 4-fold ensemble | {d_iso.mean():.4f} | {d_iso.mean()-d_med.mean():+.4f} |")
    L.append(f"| **per-voxel ORACLE mix** | **{d_or.mean():.4f}** | **{d_or.mean()-d_med.mean():+.4f}** |")
    L.append(f"| deployable (bald_median switch, LOO tau) | {np.nanmean(loo):.4f} | "
             f"{np.nanmean(loo)-d_med.mean():+.4f} |")
    L.append(f"\nbest global tau = {taus[best_global]:.3f} "
             f"(in-sample Dice {np.nanmean(deps[:, best_global]):.4f})\n")
    L.append(f"Median wrong & ISO right: {np.mean([r['recoverable_frac'] for r in rows]):.5f} "
             f"of ROI voxels; Median right & ISO wrong: "
             f"{np.mean([r['lost_frac'] for r in rows]):.5f}; both wrong: "
             f"{np.mean([r['both_wrong_frac'] for r in rows]):.5f}. "
             f"Families disagree on {np.mean([r['disagree_frac'] for r in rows]):.4f} of ROI.\n")

    L.append("## Per-class oracle ceiling\n")
    L.append("| class | Median | ISO | oracle mix | Δ oracle−Median |")
    L.append("|---|---|---|---|---|")
    for name in list(CLASSES.values()) + ["mean_fg"]:
        a = np.nanmean([r[f"dice_med_{name}"] for r in rows])
        b = np.nanmean([r[f"dice_iso_{name}"] for r in rows])
        c = np.nanmean([r[f"dice_oracle_{name}"] for r in rows])
        L.append(f"| {name} | {a:.4f} | {b:.4f} | {c:.4f} | {c-a:+.4f} |")

    L.append("\n## Switch-budget curves (mean fg Dice)\n")
    L.append("`oracle mix` may only overrule Median at the top-k% most uncertain voxels; "
             "`referral` replaces those same voxels by GT (bound for ANY post-hoc edit).\n")
    L.append("| budget k | oracle mix | referral (GT) | mix/referral |")
    L.append("|---|---|---|---|")
    mm = curves_mix.mean(axis=0); rr = curves_ref.mean(axis=0)
    for b, m_, r_ in zip(BUDGETS, mm, rr):
        frac = (m_ - mm[0]) / (r_ - rr[0]) if (r_ - rr[0]) > 1e-9 else np.nan
        L.append(f"| {b*100:g}% | {m_:.4f} | {r_:.4f} | {frac:.3f} |")

    L.append("\n## Correctness by uncertainty decile (0 = most confident)\n")
    L.append("| decile | Median correct | ISO correct | both correct | both wrong | "
             "Median only | ISO only | disagree |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in dec_rows:
        L.append(f"| {r['decile']} | {r['med_correct']:.4f} | {r['iso_correct']:.4f} | "
                 f"{r['both_correct']:.4f} | {r['both_wrong']:.4f} | {r['med_only']:.4f} | "
                 f"{r['iso_only']:.4f} | {r['disagree']:.4f} |")

    aniso = np.array([r["aniso"] for r in rows])
    lo = aniso <= np.median(aniso)
    L.append("\n## Sliced by case anisotropy (z / mean in-plane spacing)\n")
    L.append(f"median anisotropy = {np.median(aniso):.3f}, range "
             f"[{aniso.min():.3f}, {aniso.max():.3f}]\n")
    L.append("| group | n | Median | ISO | oracle mix | Δ |")
    L.append("|---|---|---|---|---|---|")
    for tag, m in (("more isotropic (≤ med)", lo), ("more anisotropic (> med)", ~lo)):
        L.append(f"| {tag} | {m.sum()} | {d_med[m].mean():.4f} | {d_iso[m].mean():.4f} | "
                 f"{d_or[m].mean():.4f} | {d_or[m].mean()-d_med[m].mean():+.4f} |")

    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    np.savez(out_dir / "curves.npz", budgets=BUDGETS, curve_mix=curves_mix,
             curve_ref=curves_ref, taus=taus, dep=deps)

    # ── plots ──────────────────────────────────────────────────────────────────
    pdir = out_dir / "plots"; pdir.mkdir(exist_ok=True)
    plt.figure(figsize=(7, 4.6))
    plt.plot(BUDGETS * 100, mm, "o-", label="oracle Median/ISO mix", lw=1.8)
    plt.plot(BUDGETS * 100, rr, "s--", label="referral to GT (upper bound)", lw=1.6, color="k")
    plt.axhline(d_med.mean(), color="gray", ls=":", label="Median alone")
    plt.xscale("symlog", linthresh=0.1)
    plt.xlabel("% most-uncertain ROI voxels the method may edit")
    plt.ylabel("mean fg Dice")
    plt.title("Per-voxel family switching vs the referral ceiling (test)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "switch_budget.png", dpi=130); plt.close()

    plt.figure(figsize=(7, 4.6))
    d = np.arange(N_DECILES)
    plt.plot(d, [r["med_correct"] for r in dec_rows], "o-", label="Median correct")
    plt.plot(d, [r["iso_correct"] for r in dec_rows], "s-", label="ISO correct")
    plt.plot(d, [r["both_wrong"] for r in dec_rows], "^-", label="both wrong")
    plt.plot(d, [r["iso_only"] for r in dec_rows], "v-", label="ISO right, Median wrong")
    plt.xlabel("entropy_median decile (0 = most confident)")
    plt.ylabel("fraction of voxels")
    plt.title("Which family is right, conditioned on uncertainty (test)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "decile_correctness.png", dpi=130); plt.close()

    print(f"\nWrote {out_dir}/report.md")
    print("\n".join(L[:14]))


if __name__ == "__main__":
    main()
