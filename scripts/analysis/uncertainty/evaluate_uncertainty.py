"""
evaluate_uncertainty.py
=======================
Turn the *saved* uncertainty-inference artifacts into (a) scalar uncertainty
maps and (b) a quantitative evaluation of how well those maps predict the
model's own segmentation errors.

Background
----------
`scripts/predict_with_uncertainty.py` perturbs each case three ways and saves the
raw ingredients per case (cropped to the predicted-foreground bbox):

    <case>_augstack.npz   uint8 [8, C, z, y, x]  8 mirror-TTA softmaxes (prob = v/255)
    <case>_maps.npz       fp16  aug_var / patch_var / app_var  [C, z, y, x]
                          + boundary_dist [z, y, x] + bbox + orig_shape
    <case>_focus.nii.gz   fp32  combined focus score [0, 1]  (cropped)
    <case>.nii.gz         uint8 argmax segmentation (FULL size, geometry anchor)

Those are only *ingredients*. Nobody ever (1) reduced them into the standard
scalar uncertainty quantities, nor (2) checked them against ground truth. This
script does both.

(1) Uncertainty signals derived / collected per voxel (in the cropped frame):
    entropy      predictive (total) uncertainty: H(mean softmax) / log C           [0,1]
    bald         mutual information  H(mean) - E_k[H(p_k)]  across the 8 TTA views  (epistemic)
    lc           least confidence    1 - max_c mean_softmax_c                       [0,1]
    aug_var      geometric TTA variance   (saved)   reduced = max over fg classes
    patch_var    context/window logit variance (saved)   reduced = max over fg classes
    app_var      appearance/resolution variance (saved)   reduced = max over fg classes
    focus        combined focus score (saved)

(2) Evaluation against the per-voxel error  e = [pred != GT]  over the ROI
    (= the cropped predicted-fg bbox + margin, the clinically relevant neighborhood):
    AUROC / AUPRC   error-detection discrimination of each signal
    AUSE            area under the sparsification-error curve (vs an oracle that
                    ranks by true error); the standard UQ ranking metric. Lower
                    is better; we also report ause_norm in [~0 oracle, ~1 random].
    ECE / MCE       calibration of the mean-softmax confidence vs correctness
    referral Dice   clinical view: correcting the top-k% most-uncertain voxels,
                    how fast does foreground Dice recover (signal vs oracle vs random)

Ground truth: the Dataset003 (LabelCropped) labels. They share spacing/direction
and z-extent with the full volume and are cropped in-plane to the label bbox, so
everything outside the crop is background by construction; GT is mapped into the
prediction frame by physical coordinates (nearest-neighbour resample) and cropped
to the same bbox. GT foreground coverage inside the ROI is measured and reported.

Outputs (under --out_dir, default experiments/nnunet/uncertainty/_analysis/<run>/<subset>):
    per_case_metrics.csv     one row per (case, signal)
    summary.csv              mean +/- std across cases per signal
    sparsification.npz       mean sparsification curves (per signal) + reliability + referral
    plots/                   sparsification.png, auroc_bar.png, reliability.png, referral.png
    report.md                human-readable summary table

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/analysis/uncertainty/evaluate_uncertainty.py \
      --unc_dir experiments/nnunet/uncertainty/<RUN_TAG>/val \
      --gt_dir  experiments/nnunet/nnUNet_raw/Dataset003_PancreasMultilabelLabelCropped/labelsTr \
      --gt_suffix _0000        # labelsTr uses rtumXXX_0000.nii.gz; labelsTs uses rtumXXX.nii.gz

Both subsets/checkpoints in one go:
  bin/pixi run python scripts/analysis/uncertainty/evaluate_uncertainty.py --auto <RUN_TAG_dir>
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Headless plotting (HPC / no display)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# The uncertainty signals we score, in report order. `derived` ones are computed
# from the augstack here; the rest are read from maps.npz / focus.nii.gz.
SIGNALS = ["entropy", "bald", "lc", "aug_var", "patch_var", "app_var", "focus"]

# Grid of "fraction of ROI voxels removed" used for sparsification / referral.
FRAC_GRID = np.linspace(0.0, 0.99, 100)


# ── Uncertainty derivation ──────────────────────────────────────────────────────
def _entropy(prob, axis=0, eps=1e-12):
    """Shannon entropy along `axis` (natural log), normalized to [0,1] by log C."""
    p = np.clip(prob, eps, 1.0)
    h = -(p * np.log(p)).sum(axis=axis)
    return (h / np.log(prob.shape[axis])).astype(np.float32)


def derive_from_augstack(npz):
    """From the [8, C, z, y, x] uint8 softmax stack compute, memory-frugally:
        mean_prob [C,z,y,x], pred [z,y,x], and the derived scalar maps
        entropy / bald / lc  [z,y,x].
    We never materialise the float32 [8, C, ...] tensor: we stream the 8 views,
    accumulating the mean softmax and the mean per-view entropy E_k[H(p_k)]."""
    sm = npz["softmax"]                 # uint8 [8, C, z, y, x]
    scale = float(npz["scale"])
    n, C = sm.shape[0], sm.shape[1]
    sum_prob = np.zeros(sm.shape[1:], dtype=np.float32)     # [C,z,y,x]
    sum_ent = np.zeros(sm.shape[2:], dtype=np.float32)      # E_k H(p_k) accum
    for k in range(n):
        pk = sm[k].astype(np.float32) / scale               # [C,z,y,x]
        sum_prob += pk
        sum_ent += _entropy(pk, axis=0)
    mean_prob = sum_prob / n
    # renormalise (uint8 rounding makes columns not sum to exactly 1)
    mean_prob /= np.clip(mean_prob.sum(axis=0, keepdims=True), 1e-6, None)
    pred = mean_prob.argmax(axis=0).astype(np.uint8)
    entropy = _entropy(mean_prob, axis=0)                   # H(mean)  (total)
    bald = np.clip(entropy - sum_ent / n, 0.0, None).astype(np.float32)  # MI (epistemic)
    lc = (1.0 - mean_prob.max(axis=0)).astype(np.float32)  # least confidence
    conf = mean_prob.max(axis=0).astype(np.float32)        # for calibration
    return mean_prob, pred, entropy, bald, lc, conf


def _fg_max(mapc):
    """Reduce a per-class [C,z,y,x] map to [z,y,x] by max over foreground classes
    (1..C-1) — matching the reduction used in the focus-score builder."""
    if mapc is None or mapc.size == 0:
        return None
    return (mapc[1:].max(axis=0) if mapc.shape[0] > 1 else mapc[0]).astype(np.float32)


# ── Ground truth into the crop frame ────────────────────────────────────────────
def gt_crop(gt_path, ref_seg_path, bbox):
    """Resample GT (LabelCropped, a physical sub-window of the full volume) onto
    the full prediction grid by physical coordinates, then crop to `bbox`."""
    ref = sitk.ReadImage(str(ref_seg_path))
    gt = sitk.ReadImage(str(gt_path))
    gtr = sitk.Resample(gt, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    a = sitk.GetArrayFromImage(gtr).astype(np.uint8)
    z0, z1, y0, y1, x0, x1 = bbox
    return a[z0:z1, y0:y1, x0:x1], a  # cropped GT, full-frame GT (for coverage)


# ── Metrics ─────────────────────────────────────────────────────────────────────
def sparsification_curve(unc, err):
    """error rate among *retained* voxels as we drop the most-uncertain first.
    Returns err(t) sampled on FRAC_GRID (t = fraction removed)."""
    order = np.argsort(-unc, kind="stable")     # most uncertain first
    return _spars_from_sorted(err[order])


def _spars_from_sorted(err_sorted):
    """Sparsification curve given the error labels already ordered most-uncertain
    first (so the top-m are the ones removed)."""
    err_sorted = err_sorted.astype(np.float64)
    N = err_sorted.size
    csum = np.cumsum(err_sorted)
    total_err = csum[-1]
    m = np.clip((FRAC_GRID * N).astype(int), 0, N - 1)
    retained = N - m
    err_retained = (total_err - csum[m - 1] * (m > 0)) / np.maximum(retained, 1)
    err_retained[0] = total_err / N
    return err_retained


def _avg_ranks(s_sorted):
    """Average (tie-corrected) 1-based ranks for an ascending-sorted array."""
    N = s_sorted.size
    pos = np.arange(1, N + 1, dtype=np.float64)
    new_grp = np.ones(N, dtype=bool); new_grp[1:] = s_sorted[1:] != s_sorted[:-1]
    grp = np.cumsum(new_grp) - 1
    sums = np.bincount(grp, weights=pos)
    cnts = np.bincount(grp)
    return (sums / cnts)[grp]


def fast_metrics(score, err, e_oracle, e_random):
    """One ascending sort → exact tie-corrected AUROC (Mann-Whitney), average
    precision (sklearn-equivalent step AP), and the sparsification curve/AUSE.
    Returns (auroc, ap, ause_raw, ause_norm, spars_curve)."""
    N = err.size
    P = int(err.sum()); Nn = N - P
    order = np.argsort(score, kind="stable")       # ascending
    s = score[order]; y = err[order].astype(np.float64)

    if P == 0 or Nn == 0:
        auroc = ap = np.nan
    else:
        ranks = _avg_ranks(s)
        auroc = float((ranks[y == 1].sum() - P * (P + 1) / 2.0) / (P * Nn))
        # AP from the descending order (reverse of ascending)
        yd = y[::-1]
        sd = s[::-1]
        tp = np.cumsum(yd); fp = np.cumsum(1.0 - yd)
        last = np.ones(N, dtype=bool); last[:-1] = sd[:-1] != sd[1:]  # end of each score group
        TP = tp[last]; FP = fp[last]
        precision = TP / np.maximum(TP + FP, 1e-12)
        recall = TP / P
        recall_prev = np.concatenate([[0.0], recall[:-1]])
        ap = float(np.sum((recall - recall_prev) * precision))

    e_signal = _spars_from_sorted(y[::-1])         # most-uncertain first = descending
    a_sig = float(np.trapezoid(e_signal - e_oracle, FRAC_GRID))
    a_rand = float(np.trapezoid(e_random - e_oracle, FRAC_GRID))
    ause_norm = a_sig / a_rand if a_rand > 1e-12 else np.nan
    return auroc, ap, a_sig, ause_norm, e_signal


def _random_sparsification(err):
    """Expected retained-error curve when removing voxels at random = constant
    prevalence (removing a random subset does not change expected error rate)."""
    prev = err.mean()
    return np.full_like(FRAC_GRID, prev, dtype=np.float64)


def ece_mce(conf, correct, n_bins=15):
    """Expected / maximum calibration error of confidence vs correctness."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    mce = 0.0
    N = conf.size
    rel_x, rel_y, rel_w = [], [], []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        acc = correct[m].mean()
        cf = conf[m].mean()
        gap = abs(acc - cf)
        w = m.sum() / N
        ece += w * gap
        mce = max(mce, gap)
        rel_x.append(cf); rel_y.append(acc); rel_w.append(w)
    return float(ece), float(mce), (np.array(rel_x), np.array(rel_y), np.array(rel_w))


def referral_dice(unc, pred, gt, fg_classes=(1, 2, 3, 4)):
    """Clinical view: sort voxels by uncertainty desc; correcting (= setting to GT)
    the top-k% most uncertain voxels, track multiclass foreground Dice.
    Returns Dice(t) on FRAC_GRID.

    Incremental O(N): maintain per-class prediction size sa[c], intersection
    inter[c] (gt size sb[c] is constant). Flipping voxel j from class `oa` to its
    GT class `g` (only when oa != g) updates sa[oa]-=1, sa[g]+=1, inter[g]+=1 —
    because after the flip cur==g==gt at j, and j never contributed to inter[oa]
    (that needs gt[j]==oa, impossible when oa!=g)."""
    pred = pred.ravel().astype(np.int16)
    gt = gt.ravel().astype(np.int16)
    order = np.argsort(-unc.ravel(), kind="stable")
    N = pred.size
    C = max(fg_classes) + 1
    sa0 = np.bincount(pred, minlength=C).astype(np.float64)
    sb = np.bincount(gt, minlength=C).astype(np.float64)
    inter0 = np.array([((pred == c) & (gt == c)).sum() for c in range(C)], dtype=np.float64)

    oa_seq = pred[order]; g_seq = gt[order]
    changed = oa_seq != g_seq
    m_idx = np.clip((FRAC_GRID * N).astype(int), 0, N)      # #voxels corrected at each t
    take = np.clip(m_idx - 1, 0, N - 1)                    # cumsum index (m=0 -> take 0, mask below)

    dices = np.zeros_like(FRAC_GRID)
    per_class = np.zeros((len(fg_classes), FRAC_GRID.size))
    valid = np.zeros(len(fg_classes), dtype=bool)
    for ci, c in enumerate(fg_classes):
        add_g = np.cumsum((g_seq == c) & changed)          # corrections that add class c
        add_oa = np.cumsum((oa_seq == c) & changed)        # corrections that remove class c
        sa_c = sa0[c] + np.where(m_idx > 0, add_g[take] - add_oa[take], 0.0)
        inter_c = inter0[c] + np.where(m_idx > 0, add_g[take], 0.0)
        denom = sa_c + sb[c]
        if denom.max() > 0:
            per_class[ci] = np.divide(2.0 * inter_c, denom, out=np.ones_like(denom),
                                      where=denom > 0)
            valid[ci] = True
    dices = per_class[valid].mean(axis=0) if valid.any() else np.ones_like(FRAC_GRID)
    return dices


# ── Per-case driver ─────────────────────────────────────────────────────────────
def process_case(case, unc_dir, gt_path, ref_seg_path):
    aug = np.load(unc_dir / f"{case}_augstack.npz")
    maps = np.load(unc_dir / f"{case}_maps.npz")
    bbox = tuple(int(v) for v in aug["bbox"])

    mean_prob, pred, entropy, bald, lc, conf = derive_from_augstack(aug)
    gtc, gt_full = gt_crop(gt_path, ref_seg_path, bbox)
    if gtc.shape != pred.shape:                     # safety (should not happen)
        raise RuntimeError(f"{case}: gt {gtc.shape} vs pred {pred.shape}")

    err = (pred != gtc).astype(np.uint8)
    correct = 1 - err
    fg_cov = (gtc > 0).sum() / max(1, (gt_full > 0).sum())   # GT fg captured by ROI

    sig = {
        "entropy": entropy, "bald": bald, "lc": lc,
        "aug_var": _fg_max(maps["aug_var"]),
        "patch_var": _fg_max(maps["patch_var"]),
        "app_var": _fg_max(maps["app_var"]),
    }
    foc_p = unc_dir / f"{case}_focus.nii.gz"
    sig["focus"] = sitk.GetArrayFromImage(sitk.ReadImage(str(foc_p))).astype(np.float32) \
        if foc_p.exists() else None

    err_flat = err.ravel()
    prev = float(err_flat.mean())
    # oracle/random sparsification references: computed once, reused across signals
    e_oracle = sparsification_curve(err_flat.astype(np.float32), err_flat)
    e_random = _random_sparsification(err_flat)
    rows = []
    spars = {}
    for name in SIGNALS:
        s = sig.get(name)
        if s is None or s.shape != pred.shape:
            continue
        sf = s.ravel().astype(np.float32)
        # discrimination (guard against a case with 0 or all errors)
        auroc, auprc, a_raw, a_norm, e_sig = fast_metrics(sf, err_flat, e_oracle, e_random)
        spars[name] = e_sig
        rows.append(dict(case=case, signal=name, n_vox=int(err_flat.size),
                         err_prevalence=prev, gt_fg_coverage=float(fg_cov),
                         auroc=auroc, auprc=auprc, auprc_lift=(auprc / prev if prev > 0 else np.nan),
                         ause=a_raw, ause_norm=a_norm))

    # calibration (confidence of the mean softmax) + oracle/random sparsification refs
    ece, mce, rel = ece_mce(conf.ravel(), correct.ravel())
    spars["_oracle"] = e_oracle
    spars["_random"] = e_random

    # referral Dice for a compact set (best-derived, focus, oracle, random)
    ref_curves = {
        "entropy": referral_dice(entropy, pred, gtc),
        "focus": referral_dice(sig["focus"], pred, gtc) if sig["focus"] is not None else None,
        "_oracle": referral_dice(err.astype(np.float32), pred, gtc),
        "_random": referral_dice(np.random.default_rng(0).random(pred.shape).astype(np.float32),
                                 pred, gtc),
    }
    return rows, spars, dict(case=case, ece=ece, mce=mce, prev=prev), rel, ref_curves


# ── Aggregation + IO ────────────────────────────────────────────────────────────
def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


def aggregate(rows):
    """mean/std across cases per signal for the key metrics."""
    out = []
    for name in SIGNALS:
        rs = [r for r in rows if r["signal"] == name]
        if not rs:
            continue
        rec = dict(signal=name, n_cases=len(rs))
        for k in ["auroc", "auprc", "auprc_lift", "ause", "ause_norm"]:
            v = np.array([r[k] for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            rec[f"{k}_mean"] = float(v.mean()) if v.size else np.nan
            rec[f"{k}_std"] = float(v.std()) if v.size else np.nan
        out.append(rec)
    # rank by AUROC desc
    out.sort(key=lambda r: (-(r["auroc_mean"] if np.isfinite(r["auroc_mean"]) else -1)))
    return out


def plots(out_dir, agg, mean_spars, rel_mean, ref_mean, cal):
    pdir = out_dir / "plots"; pdir.mkdir(parents=True, exist_ok=True)

    # 1) sparsification-error curves (retained error vs fraction removed)
    plt.figure(figsize=(7, 5))
    for name in SIGNALS:
        if name in mean_spars:
            plt.plot(FRAC_GRID, mean_spars[name], label=name, lw=1.8)
    plt.plot(FRAC_GRID, mean_spars["_oracle"], "k--", label="oracle", lw=1.5)
    plt.plot(FRAC_GRID, mean_spars["_random"], color="gray", ls=":", label="random", lw=1.5)
    plt.xlabel("fraction of ROI voxels removed (most-uncertain first)")
    plt.ylabel("error rate among retained voxels")
    plt.title("Sparsification (lower/faster = better error ranking)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "sparsification.png", dpi=130); plt.close()

    # 2) AUROC bar chart
    plt.figure(figsize=(7, 4))
    names = [r["signal"] for r in agg]
    vals = [r["auroc_mean"] for r in agg]
    errs = [r["auroc_std"] for r in agg]
    plt.bar(names, vals, yerr=errs, capsize=3, color="#4C72B0")
    plt.axhline(0.5, color="gray", ls=":", lw=1)
    plt.ylabel("error-detection AUROC"); plt.ylim(0.4, 1.0)
    plt.title("Which uncertainty signal best flags errors?")
    plt.xticks(rotation=30, ha="right"); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "auroc_bar.png", dpi=130); plt.close()

    # 3) reliability diagram
    x, y = rel_mean
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k:", label="perfect")
    plt.plot(x, y, "o-", color="#C44E52", label=f"model (ECE={cal['ece_mean']:.3f})")
    plt.xlabel("confidence (max mean-softmax)"); plt.ylabel("accuracy")
    plt.title("Calibration (ROI voxels)"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "reliability.png", dpi=130); plt.close()

    # 4) referral Dice curve
    plt.figure(figsize=(7, 5))
    for name, style in [("entropy", "-"), ("focus", "-"), ("_oracle", "--"), ("_random", ":")]:
        if ref_mean.get(name) is not None:
            plt.plot(FRAC_GRID * 100, ref_mean[name], style, label=name.strip("_"), lw=1.8)
    plt.xlabel("% of ROI voxels corrected (most-uncertain first)")
    plt.ylabel("foreground Dice after correction")
    plt.title("Referral: correcting the most-uncertain voxels first")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(pdir / "referral.png", dpi=130); plt.close()


def build_report(out_dir, run_tag, subset, n_cases, agg, cal, cov_mean):
    lines = [f"# Uncertainty evaluation — {run_tag}", "",
             f"- subset: **{subset}**   cases: **{n_cases}**",
             f"- mean GT-foreground coverage by ROI: **{cov_mean:.4f}** "
             f"(1.0 = every GT foreground voxel lies inside the analysed crop)",
             f"- calibration of mean-softmax confidence: **ECE={cal['ece_mean']:.4f}** "
             f"(±{cal['ece_std']:.4f}), MCE={cal['mce_mean']:.4f}",
             f"- mean per-voxel error prevalence in ROI: **{cal['prev_mean']:.4f}**", "",
             "## Signal ranking (mean across cases, best AUROC first)", "",
             "| signal | AUROC | AUPRC | AUPRC lift | AUSE | AUSE_norm |",
             "|---|---|---|---|---|---|"]
    for r in agg:
        lines.append("| {signal} | {a:.3f}±{as_:.3f} | {p:.3f} | {pl:.1f}× | {u:.4f} | {un:.3f} |".format(
            signal=r["signal"], a=r["auroc_mean"], as_=r["auroc_std"],
            p=r["auprc_mean"], pl=r["auprc_lift_mean"], u=r["ause_mean"], un=r["ause_norm_mean"]))
    lines += ["", "AUROC: P(uncertainty higher on a random error voxel than a random correct one); "
              "0.5 = useless. AUPRC lift = AUPRC / error-prevalence (how much better than chance "
              "at pixel precision). AUSE_norm: 0 = oracle error-ranking, 1 = random. Lower AUSE better.", ""]
    (out_dir / "report.md").write_text("\n".join(lines))
    return "\n".join(lines)


def run_one(unc_dir, gt_dir, gt_suffix, out_dir, ref_dir=None):
    unc_dir = Path(unc_dir); out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name[:-len("_augstack.npz")] for p in unc_dir.glob("*_augstack.npz"))
    if not cases:
        print(f"[WARN] no cases in {unc_dir}"); return None
    run_tag = unc_dir.parent.name; subset = unc_dir.name
    print(f"\n=== {run_tag} / {subset} : {len(cases)} cases ===")

    all_rows, spars_acc, cal_recs, rel_acc, ref_acc = [], {}, [], [], {}
    cov = []
    for i, c in enumerate(cases):
        gt_path = Path(gt_dir) / f"{c}{gt_suffix}.nii.gz"
        ref_seg = (Path(ref_dir) if ref_dir else unc_dir) / f"{c}.nii.gz"
        if not gt_path.exists():
            print(f"  [skip] {c}: no GT at {gt_path}"); continue
        rows, spars, cal, rel, refc = process_case(c, unc_dir, gt_path, ref_seg)
        all_rows += rows; cal_recs.append(cal); rel_acc.append(rel)
        cov.append(rows[0]["gt_fg_coverage"] if rows else np.nan)
        for k, v in spars.items():
            spars_acc.setdefault(k, []).append(v)
        for k, v in refc.items():
            if v is not None:
                ref_acc.setdefault(k, []).append(v)
        print(f"  [{i+1}/{len(cases)}] {c}  err={rows[0]['err_prevalence']:.4f} "
              f"cov={rows[0]['gt_fg_coverage']:.3f}")

    write_csv(out_dir / "per_case_metrics.csv", all_rows)
    agg = aggregate(all_rows)
    write_csv(out_dir / "summary.csv", agg)

    mean_spars = {k: np.mean(v, axis=0) for k, v in spars_acc.items()}
    ref_mean = {k: np.mean(v, axis=0) for k, v in ref_acc.items()}
    # reliability: weighted mean of bin accuracies over cases on a common x-grid
    rel_x = np.linspace(1.0 / 15 / 2, 1 - 1.0 / 15 / 2, 15)
    ry = np.full(15, np.nan)
    # rebuild reliability on fixed bins by re-binning stored (x,y,w)
    accs = np.zeros(15); wts = np.zeros(15)
    for (x, y, w) in rel_acc:
        b = np.clip((x * 15).astype(int), 0, 14)
        for bi, yi, wi in zip(b, y, w):
            accs[bi] += yi * wi; wts[bi] += wi
    ry = np.divide(accs, wts, out=np.full(15, np.nan), where=wts > 0)
    cal = dict(
        ece_mean=float(np.mean([r["ece"] for r in cal_recs])),
        ece_std=float(np.std([r["ece"] for r in cal_recs])),
        mce_mean=float(np.mean([r["mce"] for r in cal_recs])),
        prev_mean=float(np.mean([r["prev"] for r in cal_recs])),
    )
    cov_mean = float(np.nanmean(cov))

    np.savez_compressed(out_dir / "curves.npz", frac=FRAC_GRID,
                        **{f"spars_{k}": v for k, v in mean_spars.items()},
                        **{f"referral_{k}": v for k, v in ref_mean.items()},
                        rel_x=rel_x, rel_y=ry)
    plots(out_dir, agg, mean_spars, (rel_x, ry), ref_mean, cal)
    report = build_report(out_dir, run_tag, subset, len(cal_recs), agg, cal, cov_mean)
    print("\n" + report)
    print(f"\n[written] {out_dir}")
    return dict(run_tag=run_tag, subset=subset, agg=agg, cal=cal, cov=cov_mean)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unc_dir", help="…/<RUN_TAG>/<subset> with <case>_augstack.npz etc.")
    ap.add_argument("--gt_dir", help="dir with GT label niftis")
    ap.add_argument("--gt_suffix", default="", help="filename suffix before .nii.gz (labelsTr uses _0000)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--auto", help="a <RUN_TAG> dir (…/checkpoint_*); iterate val+test automatically")
    ap.add_argument("--gt_root", default=str(PROJECT_ROOT /
                    "experiments/nnunet/nnUNet_raw/Dataset003_PancreasMultilabelLabelCropped"))
    args = ap.parse_args()

    if args.auto:
        # auto-discover checkpoint dirs and their val/test subsets under a run tree
        root = Path(args.auto)
        ckpt_dirs = [root] if (root / "val").exists() or (root / "test").exists() \
            else sorted(d for d in root.glob("*checkpoint_*") if d.is_dir())
        summaries = []
        for ck in ckpt_dirs:
            for subset, sub, suffix in [("val", "labelsTr", "_0000"), ("test", "labelsTs", "")]:
                ud = ck / subset
                if not ud.exists():
                    continue
                out = PROJECT_ROOT / "experiments/nnunet/uncertainty/_analysis" / ck.name / subset
                s = run_one(ud, Path(args.gt_root) / sub, suffix, out)
                if s:
                    summaries.append(s)
        _write_master(summaries)
        return

    if not (args.unc_dir and args.gt_dir):
        ap.error("provide --unc_dir and --gt_dir (or use --auto)")
    out = args.out_dir or (PROJECT_ROOT / "experiments/nnunet/uncertainty/_analysis" /
                           Path(args.unc_dir).parent.name / Path(args.unc_dir).name)
    run_one(args.unc_dir, args.gt_dir, args.gt_suffix, out)


def _write_master(summaries):
    if not summaries:
        return
    root = PROJECT_ROOT / "experiments/nnunet/uncertainty/_analysis"
    lines = ["# Uncertainty evaluation — master summary", ""]
    for s in summaries:
        best = s["agg"][0]
        lines.append(f"## {s['run_tag']} / {s['subset']}")
        lines.append(f"- ROI GT-fg coverage {s['cov']:.4f} | ECE {s['cal']['ece_mean']:.4f} "
                     f"| err prevalence {s['cal']['prev_mean']:.4f}")
        lines.append(f"- best error-detector: **{best['signal']}** "
                     f"AUROC {best['auroc_mean']:.3f}, AUSE_norm {best['ause_norm_mean']:.3f}")
        lines.append("")
    (root / "MASTER_summary.md").write_text("\n".join(lines))
    (root / "master_summary.json").write_text(json.dumps(summaries, indent=2, default=float))
    print(f"\n[master] {root/'MASTER_summary.md'}")


if __name__ == "__main__":
    sys.exit(main())
