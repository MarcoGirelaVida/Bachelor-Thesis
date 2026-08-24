"""
posthoc_member_dominance.py
===========================
Phase 4 — the go/no-go test for per-voxel model selection.

The per-member oracle is worth +0.099 mean fg Dice (tumour +0.20), but capturing
it means backing a minority of 1-3 members against 5-7. That is only learnable if
some member is **systematically** right where the ensemble is contested. If
instead the winner is a different fold in every case, any policy fitted on the
training cases is fitting noise and will not transfer — the branch should be
dropped rather than pursued.

So, restricted to CONTESTED voxels (members do not all agree) and to the
ADDRESSABLE band (majority vote wrong but at least one member right):

  * P(member m correct | contested) for each of the 8 members, per case.
  * How concentrated is that? If the best member beats the worst by a wide,
    consistent margin, a fixed "trust fold X here" policy exists.
  * **Rank stability across cases** — the decisive number. For each case, rank the
    members by accuracy on its contested voxels; if the globally-best member is
    rarely the per-case best, and Kendall's W across cases is low, there is no
    systematic winner and the branch is dead.
  * A leave-one-case-out simulation of the actual policy: pick the best member on
    27 cases, apply it to the held-out case's contested voxels, and measure the
    Dice change. This is the honest payoff of "trust the systematically-best
    member", and it is what decides the question.

Also reported per class (tumour separately), since that is where the oracle
headroom lives.

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

  # from the ensmaps npz of a --save_members run (checkpoint_final; preferred,
  # because the baseline is then the *deployed* probability-averaged ensemble)
  U=experiments/nnunet/uncertainty_ensemble/..._checkpoint_final_members/test
  bin/pixi run python scripts/analysis/uncertainty/posthoc_member_dominance.py \
      --unc_dir $U --tag ckptFINAL_members

  # or from 8 per-fold prediction dirs
  P=experiments/nnunet/predictions
  bin/pixi run python scripts/analysis/uncertainty/posthoc_member_dominance.py \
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_uncertainty import gt_crop, write_csv  # noqa: E402

CLASSES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}
TUMOR = 2
N_LABELS = 5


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
    counts = np.zeros((N_LABELS,) + members.shape[1:], np.uint8)
    for lab in range(N_LABELS):
        counts[lab] = (members == lab).sum(axis=0)
    return counts.argmax(axis=0).astype(np.uint8), counts


def kendall_w(rank_matrix):
    """Kendall's coefficient of concordance over [n_cases, n_members] ranks.
    W = 1 means every case ranks the members identically (a systematic winner
    exists); W = 0 means the ordering is random across cases."""
    n, m = rank_matrix.shape
    if n < 2:
        return np.nan
    Rj = rank_matrix.sum(axis=0)
    S = ((Rj - Rj.mean()) ** 2).sum()
    denom = n ** 2 * (m ** 3 - m) / 12.0
    return float(S / denom) if denom > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unc_dir", default=None,
                    help="ensmaps dir of a --save_members run (reads `member_segs`)")
    ap.add_argument("--member_dirs", nargs="+", default=None,
                    help="8 per-fold prediction dirs (Median f0-3 then ISO f0-3)")
    ap.add_argument("--tag", default="member_dirs")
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
        cases = sorted(p.name[:-len("_ensmaps.npz")] for p in unc_dir.glob("*_ensmaps.npz"))
        if not cases:
            raise SystemExit(f"no *_ensmaps.npz under {unc_dir}")
        z0_ = np.load(unc_dir / f"{cases[0]}_ensmaps.npz")
        if "member_segs" not in z0_.files:
            raise SystemExit("the npz has no `member_segs` — needs a --save_members run "
                             "(config/unc_ensemble_median_vs_iso_ds004_members.sh)")
        names = [str(s) for s in z0_["member_names"]]
        M = len(names)
    else:
        mdirs = [Path(m) for m in args.member_dirs]
        M = len(mdirs)
        names = [f"med_f{i}" for i in range(M // 2)] + [f"iso_f{i}" for i in range(M - M // 2)]
        cases = sorted(p.name[:-len(".nii.gz")] for p in mdirs[0].glob("*.nii.gz"))
    n_med = M // 2
    out_dir = Path(args.out_dir) if args.out_dir else \
        PROJECT_ROOT / "experiments/nnunet/uncertainty_ensemble/_analysis" / \
        f"posthoc_member_dominance__{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[dominance] {len(cases)} cases, {M} members")

    rows = []
    acc_contested = np.zeros((len(cases), M))       # P(correct | contested)
    acc_addr = np.zeros((len(cases), M))            # P(correct | addressable band)
    acc_tum = np.zeros((len(cases), M))             # P(correct | contested & tumour involved)
    dice_if_trusted = np.zeros((len(cases), M))     # Dice of "vote, but member m on contested"
    base_dice = np.zeros(len(cases))

    for i, case in enumerate(cases):
        if args.unc_dir:
            z = np.load(unc_dir / f"{case}_ensmaps.npz")
            bbox = tuple(int(v) for v in z["bbox"])
            b0, b1, c0, c1, d0, d1 = bbox
            ref_path = unc_dir / f"{case}.nii.gz"
            segs = z["member_segs"].astype(np.uint8)          # [M, z, y, x]
            gt, _ = gt_crop(gt_dir / f"{case}{args.gt_suffix}.nii.gz", ref_path, bbox)
            # baseline = the DEPLOYED Median ensemble (probability-averaged argmax),
            # not a majority vote of the four member masks
            med4 = sitk.GetArrayFromImage(
                sitk.ReadImage(str(ref_path))).astype(np.uint8)[b0:b1, c0:c1, d0:d1]
        else:
            segs = np.stack([sitk.GetArrayFromImage(
                sitk.ReadImage(str(d / f"{case}.nii.gz"))).astype(np.uint8) for d in mdirs])
            gt, _ = gt_crop(gt_dir / f"{case}{args.gt_suffix}.nii.gz",
                            mdirs[0] / f"{case}.nii.gz",
                            (0, segs.shape[1], 0, segs.shape[2], 0, segs.shape[3]))
            med4, _ = majority_vote(segs[:n_med])
        vote, _ = majority_vote(segs)

        contested = (segs != segs[0]).any(axis=0)
        correct = segs == gt[None]
        any_ok = correct.any(axis=0)
        addressable = contested & (vote != gt) & any_ok
        tum_involved = contested & ((gt == TUMOR) | (segs == TUMOR).any(axis=0))

        base_dice[i] = dice_per_class(med4, gt)["mean_fg"]
        nc, na, nt = contested.sum(), addressable.sum(), tum_involved.sum()
        for m in range(M):
            acc_contested[i, m] = correct[m][contested].mean() if nc else np.nan
            acc_addr[i, m] = correct[m][addressable].mean() if na else np.nan
            acc_tum[i, m] = correct[m][tum_involved].mean() if nt else np.nan
            s = med4.copy()
            s[contested] = segs[m][contested]
            dice_if_trusted[i, m] = dice_per_class(s, gt)["mean_fg"]

        rows.append(dict(case=case, n_contested=int(nc), frac_contested=float(contested.mean()),
                         n_addressable=int(na), base_dice=base_dice[i],
                         best_member=names[int(np.nanargmax(acc_contested[i]))],
                         best_acc=float(np.nanmax(acc_contested[i])),
                         worst_acc=float(np.nanmin(acc_contested[i]))))
        print(f"  [{i+1:2d}/{len(cases)}] {case}  contested={contested.mean():.4f}  "
              f"best={rows[-1]['best_member']} ({rows[-1]['best_acc']:.4f} vs worst "
              f"{rows[-1]['worst_acc']:.4f})", flush=True)

    write_csv(out_dir / "per_case.csv", rows)
    np.savez(out_dir / "member_acc.npz", names=np.array(names), acc_contested=acc_contested,
             acc_addr=acc_addr, acc_tum=acc_tum, dice_if_trusted=dice_if_trusted,
             base_dice=base_dice, cases=np.array(cases))

    # ranks: 1 = best on this case
    ranks = np.argsort(np.argsort(-acc_contested, axis=1), axis=1) + 1
    W = kendall_w(ranks)
    global_best = int(np.nanargmax(acc_contested.mean(axis=0)))
    per_case_best = ranks.argmin(axis=1)
    hit = int((per_case_best == global_best).sum())

    # LOO policy: trust the member that was best on the other 27 cases
    loo = np.empty(len(cases))
    picks = []
    for i in range(len(cases)):
        o = np.delete(np.arange(len(cases)), i)
        b = int(np.nanargmax(acc_contested[o].mean(axis=0)))
        picks.append(b)
        loo[i] = dice_if_trusted[i, b]

    L = []
    L.append("# Phase 4 — is any single fold systematically right on contested voxels?\n")
    L.append(f"source: `{args.tag}`, {len(cases)} test cases, {M} members. "
             "Contested = the members do not all agree "
             f"(mean {np.mean([r['frac_contested'] for r in rows]):.4f} of the volume).\n")

    L.append("## Accuracy on contested voxels, per member\n")
    L.append("| member | P(correct \\| contested) | P(correct \\| addressable) | "
             "P(correct \\| tumour contested) | mean rank |")
    L.append("|---|---|---|---|---|")
    order = np.argsort(-np.nanmean(acc_contested, axis=0))
    for m in order:
        L.append(f"| {names[m]} | {np.nanmean(acc_contested[:,m]):.4f} | "
                 f"{np.nanmean(acc_addr[:,m]):.4f} | {np.nanmean(acc_tum[:,m]):.4f} | "
                 f"{ranks[:,m].mean():.2f} |")
    spread = np.nanmean(acc_contested, axis=0)
    L.append(f"\nBest-minus-worst member gap: **{spread.max()-spread.min():.4f}** "
             f"(best `{names[global_best]}` {spread.max():.4f}).\n")

    L.append("## Is the winner stable across cases?\n")
    L.append(f"- Kendall's W (concordance of member rankings across cases): **{W:.3f}** "
             "(1 = identical ordering everywhere, 0 = random)")
    L.append(f"- The globally-best member (`{names[global_best]}`) is also the per-case best "
             f"in **{hit}/{len(cases)}** cases (chance = {len(cases)/M:.1f})")
    L.append(f"- Per-case best member counts: " +
             ", ".join(f"`{names[m]}`x{int((per_case_best==m).sum())}" for m in range(M)) + "\n")

    L.append("## The actual policy, leave-one-case-out\n")
    L.append("Replace the reference prediction by member m on every contested voxel, where m "
             "is whichever member was best on the other 27 cases.\n")
    L.append("| | mean fg Dice |")
    L.append("|---|---|")
    L.append(f"| Median 4-fold vote (baseline) | {base_dice.mean():.4f} |")
    L.append(f"| **LOO 'trust the best member'** | **{loo.mean():.4f}** "
             f"({loo.mean()-base_dice.mean():+.4f}) |")
    L.append(f"| in-sample best fixed member | {dice_if_trusted.mean(axis=0).max():.4f} "
             f"({dice_if_trusted.mean(axis=0).max()-base_dice.mean():+.4f}) |")
    L.append(f"| per-case oracle member | {dice_if_trusted.max(axis=1).mean():.4f} "
             f"({dice_if_trusted.max(axis=1).mean()-base_dice.mean():+.4f}) |")
    L.append(f"\nmembers picked by LOO: " +
             ", ".join(sorted({names[p] for p in picks})) + "\n")

    verdict = ("SYSTEMATIC winner — worth pursuing a per-voxel selector"
               if (W > 0.5 and loo.mean() - base_dice.mean() > 0.005)
               else "NO systematic winner — per-voxel model selection should be DROPPED")
    L.append(f"## Verdict\n\n**{verdict}.**\n")
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    print(f"\nWrote {out_dir}/report.md")
    print("\n".join(L))


if __name__ == "__main__":
    main()
