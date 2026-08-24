"""
posthoc_member_oracle.py
========================
Phase 4 — the **per-member** oracle: how much is there to win by choosing, at
every voxel, among the 8 individual models (Median folds 0-3, ISO folds 0-3)
rather than only between the two family means?

Why this supersedes the family version
--------------------------------------
`posthoc_family_oracle.py` measured a per-voxel choice between the Median-
ensemble mean and the ISO-ensemble mean: ceiling +0.022 mean fg Dice, and 87% of
the Median errors were errors ISO made too. But averaging 4 folds inside each
family destroys exactly the diversity a per-voxel selector could exploit — if
fold 2 alone is right somewhere, the family mean has already outvoted it. The
honest ceiling for "pick the right model per voxel" is therefore measured over
the 8 **members**, which is what this script does. It needs `member_segs` in the
ensmaps npz, produced by a run with `--save_members`
(config/unc_ensemble_median_vs_iso_ds004_members.sh).

Reported per case, inside the saved ROI:

  * Dice of each individual member, of the Median/ISO family argmaxes, and of the
    8-member majority vote.
  * ORACLE-8: at each voxel take the label of any member that matches GT
    (equivalently: the voxel is correct iff at least one member is correct).
    This is the absolute ceiling of per-voxel model selection.
  * ORACLE-2 (family) for direct comparison with the earlier gate experiment.
  * **Consensus profile**: the distribution of "how many of the 8 members are
    correct at this voxel" (0..8). The 0-bucket is the irreducible core — no
    per-voxel selector, however clever, can touch it. The 1..3 buckets are where
    an oracle wins but a majority vote loses, i.e. the part that is theoretically
    reachable only by a selector that can back a minority.
  * **Deployable** counterparts, using no ground truth: majority vote, and
    "back the minority where ensemble uncertainty is high" — the latter tests
    whether uncertainty can identify the voxels where the minority is right.
  * Switch-budget curve, as in the family gate: oracle restricted to the top-k%
    most uncertain voxels, against the referral-to-GT bound.

Two input modes
---------------
`--unc_dir`     read `member_segs` from the ensmaps npz (checkpoint_final run,
                consistent with every other Phase 4 number; needs the members
                re-run).
`--member_dirs` read the 8 members from ordinary per-fold prediction folders
                under experiments/nnunet/predictions/. These already exist for
                checkpoint_**best**, so this mode gives the answer with no GPU at
                all — at the price of a checkpoint that differs from the rest of
                the study. In this mode the family "ensembles" are majority votes
                over their 4 folds rather than softmax averages, which is stated
                in the report.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/posthoc_member_oracle.py \
      --unc_dir experiments/nnunet/uncertainty_ensemble/Dataset004_PancreasMultilabelCropped2__MEDIANvsISO__checkpoint_final_members/test

  P=experiments/nnunet/predictions
  bin/pixi run python scripts/analysis/uncertainty/posthoc_member_oracle.py \
      --member_dirs $P/DS4__nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres__f{0,1,2,3}__best/test \
                    $P/DS4__nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres__f{0,1,2,3}__best/test \
      --tag ckptBEST_preview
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
TUMOR = 2
N_LABELS = 5
BUDGETS = np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0])


def dice_per_class(pred, gt):
    out = {}
    for c, name in CLASSES.items():
        g = gt == c
        ng = int(g.sum())
        if ng == 0:
            out[name] = np.nan
            continue
        p = pred == c
        out[name] = 2.0 * int((p & g).sum()) / (int(p.sum()) + ng)
    out["mean_fg"] = float(np.nanmean([out[n] for n in CLASSES.values()]))
    return out


def majority_vote(members):
    """Per-voxel plurality label over `members` [M, ...] (ties -> lowest label,
    matching np.argmax on the vote histogram)."""
    counts = np.zeros((N_LABELS,) + members.shape[1:], np.uint8)
    for lab in range(N_LABELS):
        counts[lab] = (members == lab).sum(axis=0)
    return counts.argmax(axis=0).astype(np.uint8), counts


def analyse(case, members, names, med, iso, gt, unc, row=None):
    """Shared core: given the 8 member argmaxes plus the two family predictions,
    compute every Dice, the consensus profile and (if `unc` is given) the
    switch-budget curve. Kept separate from I/O so both input modes agree
    exactly on the definitions."""
    row = dict(row or {}, case=case, n_vox=int(med.size))
    correct = members == gt[None]
    n_correct = correct.sum(axis=0).astype(np.uint8)
    any_ok = n_correct > 0

    oracle8 = med.copy(); oracle8[any_ok] = gt[any_ok]
    oracle2 = np.where((med != gt) & (iso == gt), iso, med)
    # intra-family ceiling: choose only among the 4 Median folds. Isolates how
    # much of the per-member headroom is fold diversity rather than spacing.
    n_med = len(names) // 2
    med_ok = (members[:n_med] == gt[None]).any(axis=0)
    oracle_med4 = med.copy(); oracle_med4[med_ok] = gt[med_ok]

    vote, counts = majority_vote(members)

    # ── DEPLOYABLE rule: back a tumour minority ────────────────────────────────
    # The oracle's headroom sits almost entirely in tumour, and the probability
    # study showed the tumour is systematically under-segmented at the argmax.
    # The discrete twin of lowering the probability threshold is lowering the
    # *vote* threshold: call tumour wherever at least k of the members do, even
    # if they are outvoted. k = ceil(M/2) reproduces the plain majority vote.
    for k in range(1, len(names) + 1):
        s = vote.copy()
        s[counts[TUMOR] >= k] = TUMOR
        d = dice_per_class(s, gt)
        row[f"votek{k}_tumor"] = d["tumor"]
        row[f"votek{k}_mean_fg"] = d["mean_fg"]

    for tag, seg in (("med", med), ("iso", iso), ("vote", vote), ("oracle2", oracle2),
                     ("oracle_med4", oracle_med4), ("oracle8", oracle8)):
        for k, v in dice_per_class(seg, gt).items():
            row[f"dice_{tag}_{k}"] = v
    for mi, nm in enumerate(names):
        row[f"dice_{nm}_mean_fg"] = dice_per_class(members[mi], gt)["mean_fg"]

    prof = np.bincount(n_correct.ravel(), minlength=len(names) + 1)[:len(names) + 1] / n_correct.size
    for k in range(len(names) + 1):
        row[f"ncorrect_{k}"] = float(prof[k])
    vote_err = vote != gt
    row["vote_err_frac"] = float(vote_err.mean())
    row["vote_err_recoverable"] = float((vote_err & any_ok).mean())

    if unc is None:
        return row, None, None
    order = np.argsort(-unc.ravel(), kind="stable")
    n = order.size
    med_f = med.ravel(); gt_f = gt.ravel(); ok_f = any_ok.ravel()
    cm, cr = [], []
    for b in BUDGETS:
        k = int(round(b * n))
        mask = np.zeros(n, bool); mask[order[:k]] = True
        s = med_f.copy(); m = mask & ok_f; s[m] = gt_f[m]
        cm.append(dice_per_class(s.reshape(med.shape), gt)["mean_fg"])
        s = med_f.copy(); s[mask] = gt_f[mask]
        cr.append(dice_per_class(s.reshape(med.shape), gt)["mean_fg"])
    return row, np.array(cm), np.array(cr)


def process_case_dirs(case, member_dirs, gt_dir, gt_suffix):
    """Members read from ordinary per-fold prediction folders. No softmax is
    available, so each family's 'ensemble' is the majority vote of its 4 folds."""
    segs, names = [], []
    for d in member_dirs:
        f = d / f"{case}.nii.gz"
        if not f.exists():
            raise RuntimeError(f"{case}: missing member prediction {f}")
        segs.append(sitk.GetArrayFromImage(sitk.ReadImage(str(f))).astype(np.uint8))
        names.append(d.parent.name.split("__")[-2] + "_" +
                     ("median" if "Median" in d.parent.name else "iso"))
    members = np.stack(segs)
    ref_path = member_dirs[0] / f"{case}.nii.gz"
    full = (0, members.shape[1], 0, members.shape[2], 0, members.shape[3])
    gt, _ = gt_crop(gt_dir / f"{case}{gt_suffix}.nii.gz", ref_path, full)
    n_med = len(member_dirs) // 2
    med, _ = majority_vote(members[:n_med])
    iso, _ = majority_vote(members[n_med:])
    return analyse(case, members, names, med, iso, gt, None)


def process_case(case, unc_dir, gt_dir, gt_suffix):
    z = np.load(unc_dir / f"{case}_ensmaps.npz")
    if "member_segs" not in z.files:
        raise RuntimeError(
            f"{case}: no `member_segs` in the npz — this analysis needs a run with "
            "--save_members (config/unc_ensemble_median_vs_iso_ds004_members.sh)")
    bbox = tuple(int(v) for v in z["bbox"])
    z0, z1, y0, y1, x0, x1 = bbox
    ref_path = unc_dir / f"{case}.nii.gz"

    members = z["member_segs"]                          # [8, z, y, x] uint8
    names = [str(s) for s in z["member_names"]]
    med = sitk.GetArrayFromImage(sitk.ReadImage(str(ref_path))).astype(np.uint8)[z0:z1, y0:y1, x0:x1]
    iso = sitk.GetArrayFromImage(
        sitk.ReadImage(str(unc_dir / f"{case}_iso.nii.gz"))).astype(np.uint8)[z0:z1, y0:y1, x0:x1]
    gt, _ = gt_crop(gt_dir / f"{case}{gt_suffix}.nii.gz", ref_path, bbox)
    unc = z["entropy_median"].astype(np.float32)
    return analyse(case, members, names, med, iso, gt, unc)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unc_dir", default=None)
    ap.add_argument("--member_dirs", nargs="+", default=None,
                    help="8 per-fold prediction dirs (Median f0-3 then ISO f0-3)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--gt_dir", default=str(PROJECT_ROOT / "experiments/nnunet/nnUNet_raw"
                                            / "Dataset004_PancreasMultilabelCropped2/labelsTs"))
    ap.add_argument("--gt_suffix", default="_0000")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    if bool(args.unc_dir) == bool(args.member_dirs):
        raise SystemExit("give exactly one of --unc_dir or --member_dirs")

    gt_dir = Path(args.gt_dir)
    if args.unc_dir:
        unc_dir = Path(args.unc_dir)
        src = f"{unc_dir.parent.name}__{unc_dir.name}"
        cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc_dir.glob("*_ensmaps.npz"))
        if not cases:
            raise SystemExit(f"no *_ensmaps.npz under {unc_dir}")
    else:
        mdirs = [Path(m) for m in args.member_dirs]
        for m in mdirs:
            if not m.is_dir():
                raise SystemExit(f"missing member dir {m}")
        src = args.tag or "member_dirs"
        cases = sorted(p.name[:-len(".nii.gz")] for p in mdirs[0].glob("*.nii.gz"))
    out_dir = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / \
        f"posthoc_member_oracle__{args.tag or src}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[member-oracle] {len(cases)} cases ({src})")

    rows, CM, CR, names = [], [], [], None
    for i, c in enumerate(cases, 1):
        if args.unc_dir:
            r, cm, cr = process_case(c, unc_dir, gt_dir, args.gt_suffix)
        else:
            r, cm, cr = process_case_dirs(c, mdirs, gt_dir, args.gt_suffix)
        names = [k[len("dice_"):-len("_mean_fg")] for k in r
                 if k.startswith("dice_") and k.endswith("_mean_fg")
                 and k[len("dice_"):-len("_mean_fg")] not in
                 ("med", "iso", "vote", "oracle2", "oracle8", "oracle_med4")]
        rows.append(r)
        if cm is not None:
            CM.append(cm); CR.append(cr)
        print(f"  [{i:2d}/{len(cases)}] {c}  med={r['dice_med_mean_fg']:.4f} "
              f"vote={r['dice_vote_mean_fg']:.4f} "
              f"oracle2={r['dice_oracle2_mean_fg']:.4f} "
              f"oracle8={r['dice_oracle8_mean_fg']:.4f}", flush=True)

    write_csv(out_dir / "per_case.csv", rows)
    if CM:
        CM = np.vstack(CM); CR = np.vstack(CR)
        np.savez(out_dir / "curves.npz", budgets=BUDGETS, curve_mix=CM, curve_ref=CR)

    def mfg(tag):
        return float(np.nanmean([r[f"dice_{tag}_mean_fg"] for r in rows]))
    base = mfg("med")

    n_mem = len(names)
    L = []
    L.append(f"# Phase 4 — per-MEMBER oracle ({n_mem} models: Median f0-3 + ISO f0-3)\n")
    L.append(f"source: `{src}`  ({len(rows)} test cases)\n")
    if not args.unc_dir:
        L.append("> Members come from per-fold **checkpoint_best** prediction folders, and "
                 "each family's row is the **majority vote** of its 4 folds (no softmax is "
                 "stored there). The rest of Phase 4 uses checkpoint_final softmax "
                 "ensembles, so treat the absolute Dice as indicative and the *gaps* as "
                 "the result.\n")
    L.append("## Mean fg Dice\n")
    L.append("| predictor | mean fg Dice | Δ vs Median ensemble |")
    L.append("|---|---|---|")
    for nm in names:
        v = float(np.nanmean([r[f"dice_{nm}_mean_fg"] for r in rows]))
        L.append(f"| member {nm} | {v:.4f} | {v-base:+.4f} |")
    for tag, lbl in (("med", "Median 4-fold"), ("iso", "ISO 4-fold"),
                     ("vote", f"{n_mem}-member majority vote")):
        L.append(f"| **{lbl}** | {mfg(tag):.4f} | {mfg(tag)-base:+.4f} |")
    L.append(f"| *ORACLE-4 (Median folds only)* | *{mfg('oracle_med4'):.4f}* | "
             f"*{mfg('oracle_med4')-base:+.4f}* |")
    L.append(f"| *ORACLE-2 (family, per voxel)* | *{mfg('oracle2'):.4f}* | "
             f"*{mfg('oracle2')-base:+.4f}* |")
    L.append(f"| **ORACLE-{n_mem} (member, per voxel)** | **{mfg('oracle8'):.4f}** | "
             f"**{mfg('oracle8')-base:+.4f}** |")
    L.append("\nPer-class ORACLE-%d:\n" % n_mem)
    L.append("| class | Median | vote | oracle-%d |" % n_mem)
    L.append("|---|---|---|---|")
    for name in list(CLASSES.values()) + ["mean_fg"]:
        L.append(f"| {name} | {np.nanmean([r[f'dice_med_{name}'] for r in rows]):.4f} | "
                 f"{np.nanmean([r[f'dice_vote_{name}'] for r in rows]):.4f} | "
                 f"{np.nanmean([r[f'dice_oracle8_{name}'] for r in rows]):.4f} |")

    L.append(f"\n## Consensus profile — how many of the {n_mem} members are correct\n")
    L.append("The k=0 row is the **irreducible core**: no per-voxel model selection can "
             f"fix it. Rows k=1..{n_mem//2} are where an oracle wins but a majority vote "
             "cannot — they require backing a minority of the ensemble.\n")
    L.append("| correct members | share of ROI |")
    L.append("|---|---|")
    for k in range(n_mem + 1):
        L.append(f"| {k} | {np.mean([r[f'ncorrect_{k}'] for r in rows]):.5f} |")
    ve = np.mean([r["vote_err_frac"] for r in rows])
    vr = np.mean([r["vote_err_recoverable"] for r in rows])
    L.append(f"\nMajority-vote error {ve:.5f} of ROI, of which {vr:.5f} "
             f"({100*vr/max(ve,1e-9):.1f}%) had at least one correct member — "
             "the entire budget available to any per-voxel selector.\n")

    L.append("## Deployable rule — back a tumour minority\n")
    L.append("Call tumour wherever at least k members do, even when outvoted. "
             f"k={n_mem//2+1} is the plain majority vote; small k trades precision for "
             "recall on a class the ensemble under-segments. k is honest only if chosen "
             "on other data — the leave-one-case-out column does that.\n")
    L.append("| k | tumour Dice | mean fg Dice |")
    L.append("|---|---|---|")
    vt = np.array([[r[f"votek{k}_tumor"] for k in range(1, n_mem + 1)] for r in rows], float)
    vm = np.array([[r[f"votek{k}_mean_fg"] for k in range(1, n_mem + 1)] for r in rows], float)
    for ki in range(n_mem):
        L.append(f"| {ki+1} | {np.nanmean(vt[:, ki]):.4f} | {np.nanmean(vm[:, ki]):.4f} |")
    loo = np.empty(len(rows))
    for i in range(len(rows)):
        o = np.delete(np.arange(len(rows)), i)
        loo[i] = vt[i, int(np.nanargmax(np.nanmean(vt[o], axis=0)))]
    bt = np.nanmean([r["dice_vote_tumor"] for r in rows])
    L.append(f"\nBest k in-sample: {int(np.nanargmax(np.nanmean(vt, axis=0)))+1}; "
             f"**leave-one-case-out tumour Dice {np.nanmean(loo):.4f}** vs majority vote "
             f"{bt:.4f} ({np.nanmean(loo)-bt:+.4f}).\n")

    if len(CM):
        L.append("## Switch-budget (oracle restricted to the most uncertain voxels)\n")
        L.append(f"| budget k | oracle-{n_mem} | referral to GT | oracle/referral |")
        L.append("|---|---|---|---|")
        mm = CM.mean(axis=0); rr = CR.mean(axis=0)
        for b, m_, r_ in zip(BUDGETS, mm, rr):
            f = (m_ - mm[0]) / (r_ - rr[0]) if (r_ - rr[0]) > 1e-9 else np.nan
            L.append(f"| {b*100:g}% | {m_:.4f} | {r_:.4f} | {f:.3f} |")
    (out_dir / "report.md").write_text("\n".join(L) + "\n")

    pdir = out_dir / "plots"; pdir.mkdir(exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    prof = [np.mean([r[f"ncorrect_{k}"] for r in rows]) for k in range(n_mem + 1)]
    plt.bar(range(n_mem + 1), prof, color="#55A868")
    plt.yscale("log")
    plt.xlabel(f"number of the {n_mem} members that are correct at the voxel")
    plt.ylabel("share of ROI voxels (log)")
    plt.title("Member consensus profile (test)")
    plt.grid(alpha=.3, axis="y"); plt.tight_layout()
    plt.savefig(pdir / "consensus_profile.png", dpi=130); plt.close()

    if len(CM):
        plt.figure(figsize=(7, 4.5))
        plt.plot(BUDGETS * 100, mm, "o-", lw=1.8, label=f"oracle-{n_mem} (per-member)")
        plt.plot(BUDGETS * 100, rr, "s--", color="k", lw=1.5, label="referral to GT")
        plt.axhline(base, color="gray", ls=":", label="Median ensemble")
        plt.xscale("symlog", linthresh=0.1)
        plt.xlabel("% most-uncertain ROI voxels the method may edit")
        plt.ylabel("mean fg Dice")
        plt.title("Per-member oracle vs the referral ceiling (test)")
        plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(pdir / "member_switch_budget.png", dpi=130); plt.close()

    print(f"\nWrote {out_dir}/report.md")
    print("\n".join(L))


if __name__ == "__main__":
    main()
