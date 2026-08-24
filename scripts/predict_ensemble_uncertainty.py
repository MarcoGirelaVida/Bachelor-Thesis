"""
predict_ensemble_uncertainty.py
===============================
Ensemble-based uncertainty inference for TWO nnU-Net model families that differ
in their spacing assumption (Median vs ISO), each a 4-fold ensemble.

Motivation
----------
The earlier per-model TTA approach (scripts/predict_with_uncertainty.py) showed
that geometric-TTA / entropy flag errors well but the sliding-window `patch_var`
is useless. Instead of salvaging it, this script uses the more principled
epistemic signal — *disagreement between genuinely different models*:

  • within-family (fold) disagreement  : BALD across the 4 folds of one ensemble
  • between-family (spacing) disagreement: Median-ensemble softmax vs ISO-ensemble
    softmax. The two families are identical except for the target spacing, so their
    disagreement isolates "how much does the answer depend on the resolution
    assumption" — an interpretable epistemic axis.

We also form the full 8-model grand ensemble and decompose its predictive
uncertainty into aleatoric (mean per-model entropy) + epistemic (between-model
disagreement = BALD over the 8 members).

Per fold we run standard nnU-Net inference *with mirror TTA* (built in) and export
the softmax back to the original image geometry, where Median and ISO probabilities
live on the same grid and are directly comparable.

Outputs per case (cropped to the Median-ensemble predicted-foreground bbox+margin):
  <case>_ensmaps.npz   float16 scalar maps [z,y,x] (all in the crop frame):
       entropy_grand   H(mean of 8 members)                 total predictive unc.
       aleatoric       mean_m H(p_m)  over the 8 members     data/label noise
       epistemic       entropy_grand - aleatoric            model disagreement (BALD-8)
       entropy_median  H(median-ensemble mean)              total unc. of the winner
       lc_median       1 - max_c median-ensemble mean       least confidence (winner)
       bald_median     H(med_mean) - mean_fold H(p_fold)    Median fold disagreement
       entropy_iso     H(iso-ensemble mean)                 total unc. of the ISO family
       lc_iso          1 - max_c iso-ensemble mean          least confidence (ISO)
       bald_iso        same for the ISO ensemble            ISO fold disagreement
       intermodel_jsd  JSD(median_mean || iso_mean)/log2    spacing disagreement [0,1]
       intermodel_var  max_c Var over {median_mean, iso_mean}  spacing disagreement (var)
       + bbox (z0,z1,y0,y1,x0,x1) + orig_shape (z,y,x)
       with --save_members, also member_segs uint8 [8,z,y,x] + member_names
  <case>.nii.gz         uint8 Median-ensemble argmax  (FULL size, geometry anchor)
  <case>_iso.nii.gz     uint8 ISO-ensemble argmax     (FULL size, for disagreement viz)

Usage
-----
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  bin/pixi run python scripts/predict_ensemble_uncertainty.py \
      --median_dir <nnUNet_results>/Dataset004_.../nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres \
      --iso_dir    <nnUNet_results>/Dataset004_.../nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres \
      --folds 0 1 2 3 --checkpoint checkpoint_final \
      --input_dir <staging with rtumXXX_0000.nii.gz> \
      --output_dir experiments/nnunet/uncertainty_ensemble/<tag>/test
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.export_prediction import (
    convert_predicted_logits_to_segmentation_with_correct_shape,
)
from nnunetv2.utilities.helpers import empty_cache

EPS = 1e-12
# Segmentation classes (background = 0 omitted): tumor is the clinically hard one.
CLASS_NAMES = {1: "pancreas", 2: "tumor", 3: "veins", 4: "arteries"}


# ── small scalar-map helpers (natural log, normalized to [0,1] by log C) ────────
def entropy(prob, axis=0):
    p = np.clip(prob, EPS, 1.0)
    h = -(p * np.log(p)).sum(axis=axis)
    return (h / np.log(prob.shape[axis])).astype(np.float32)


def binary_entropy(p):
    """Binary (one-vs-rest) Shannon entropy of a single class-probability map,
    normalized to [0,1] by log 2. High where p≈0.5 (model unsure whether this
    voxel IS the class) — the class-specific analogue of predictive entropy."""
    pc = np.clip(p, EPS, 1.0 - EPS)
    h = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
    return (h / np.log(2.0)).astype(np.float32)


def jsd(p, q, axis=0):
    """Jensen-Shannon divergence between two per-voxel class distributions,
    normalized to [0,1] by log 2 (natural log)."""
    m = 0.5 * (p + q)
    pc = np.clip(p, EPS, 1.0); qc = np.clip(q, EPS, 1.0); mc = np.clip(m, EPS, 1.0)
    kl_pm = (pc * (np.log(pc) - np.log(mc))).sum(axis=axis)
    kl_qm = (qc * (np.log(qc) - np.log(mc))).sum(axis=axis)
    return (0.5 * (kl_pm + kl_qm) / np.log(2.0)).astype(np.float32)


def fg_max_var_between(p, q):
    """max over foreground classes of the 2-sample variance between prob maps p,q.
    Var of {a,b} = ((a-b)/2)^2, so this is max_c ((p_c - q_c)/2)^2."""
    v = ((p - q) * 0.5) ** 2                     # [C, *]
    return (v[1:].max(axis=0) if v.shape[0] > 1 else v[0]).astype(np.float32)


def foreground_bbox(seg, margin):
    fg = np.argwhere(seg > 0)
    if fg.size == 0:
        return (0, seg.shape[0], 0, seg.shape[1], 0, seg.shape[2])
    lo = fg.min(axis=0); hi = fg.max(axis=0) + 1
    z0, y0, x0 = np.maximum(lo - margin, 0).astype(int)
    z1, y1, x1 = np.minimum(hi + margin, seg.shape).astype(int)
    return (z0, z1, y0, y1, x0, x1)


def crop_zyx(arr, bbox):
    z0, z1, y0, y1, x0, x1 = bbox
    return arr[..., z0:z1, y0:y1, x0:x1]


def write_nii(arr_zyx, path, ref_img, bbox=None):
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr_zyx))
    if bbox is None:
        img.CopyInformation(ref_img)
    else:
        z0, _, y0, _, x0, _ = bbox
        img.SetSpacing(ref_img.GetSpacing())
        img.SetDirection(ref_img.GetDirection())
        img.SetOrigin(ref_img.TransformIndexToPhysicalPoint([int(x0), int(y0), int(z0)]))
    sitk.WriteImage(img, path)


# ── build a predictor for one model family and initialise all folds ─────────────
def make_predictor(model_dir, folds, checkpoint, device):
    p = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=True,   # standard nnU-Net TTA
        perform_everything_on_device=(device.type == "cuda"),
        device=device, verbose=False, allow_tqdm=True)
    p.initialize_from_trained_model_folder(model_dir, tuple(folds),
                                           checkpoint_name=f"{checkpoint}.pth")
    return p


@torch.inference_mode()
def family_mean_and_entropy(predictor, data, properties, keep_member_segs=False):
    """Run every fold of one family on the preprocessed `data`, export each fold's
    softmax to ORIGINAL geometry, and return
        (mean_prob [C,*], mean_fold_entropy [*], mean_prob_sq [C,*], member_segs).
    Mirrors nnUNetPredictor.predict_logits_from_preprocessed_data but keeps the
    per-fold reductions instead of only the averaged logits. The extra
    mean_prob_sq = E_fold[p_c^2] lets us form per-class member variance downstream
    (Var_c = E[p_c^2] - E[p_c]^2), which is what a tumor-specific epistemic map
    needs — impossible from the foreground-reduced scalars alone.

    `keep_member_segs` additionally returns each fold's own argmax [n_folds, *].
    Only the family MEANS are otherwise kept, which makes a per-member (rather
    than per-family) oracle impossible after the fact — the individual folds are
    exactly the granularity a "which of the 8 models is right here" analysis
    needs, and uint8 argmaps cost far less than 8 float softmaxes."""
    from nnunetv2.utilities.helpers import empty_cache as _ec
    sum_prob = None
    sum_prob_sq = None
    sum_ent = None
    member_segs = [] if keep_member_segs else None
    n = len(predictor.list_of_parameters)
    for params in predictor.list_of_parameters:
        net = predictor.network
        if hasattr(net, "_orig_mod"):
            net._orig_mod.load_state_dict(params)
        else:
            net.load_state_dict(params)
        logits = predictor.predict_sliding_window_return_logits(data).to("cpu")
        _, probs = convert_predicted_logits_to_segmentation_with_correct_shape(
            logits, predictor.plans_manager, predictor.configuration_manager,
            predictor.label_manager, properties, return_probabilities=True)
        probs = probs.astype(np.float32)          # [C, *orig]
        del logits
        if keep_member_segs:
            member_segs.append(probs.argmax(axis=0).astype(np.uint8))
        if sum_prob is None:
            sum_prob = probs.copy()
            sum_prob_sq = probs * probs
            sum_ent = entropy(probs, axis=0)
        else:
            sum_prob += probs
            sum_prob_sq += probs * probs
            sum_ent += entropy(probs, axis=0)
        del probs
        _ec(predictor.device)
    return sum_prob / n, (sum_ent / n).astype(np.float32), sum_prob_sq / n, member_segs


def main():
    ap = argparse.ArgumentParser(description="Ensemble (Median vs ISO) uncertainty inference.")
    ap.add_argument("--median_dir", required=True)
    ap.add_argument("--iso_dir", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--checkpoint", default="checkpoint_final")
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--crop_margin", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_members", action="store_true",
                    help="also store each individual fold's argmax (uint8 [8,z,y,x]) so a "
                         "PER-MEMBER oracle is possible, not just per-family")
    args = ap.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    pred_med = make_predictor(args.median_dir, args.folds, args.checkpoint, device)
    pred_iso = make_predictor(args.iso_dir, args.folds, args.checkpoint, device)

    # Independent input/output lists per family (different preprocessing), same order.
    lol_m, ofiles_m, _ = pred_med._manage_input_and_output_lists(
        args.input_dir, args.output_dir, None, overwrite=True, part_id=0, num_parts=1,
        save_probabilities=False)
    lol_i, ofiles_i, _ = pred_iso._manage_input_and_output_lists(
        args.input_dir, args.output_dir, None, overwrite=True, part_id=0, num_parts=1,
        save_probabilities=False)
    if not lol_m:
        print("[WARN] no cases in input dir."); return
    ref_by_case = {os.path.basename(of): lol[0] for of, lol in zip(ofiles_m, lol_m)}

    it_m = pred_med._internal_get_data_iterator_from_lists_of_filenames(lol_m, None, ofiles_m, 3)
    it_i = pred_iso._internal_get_data_iterator_from_lists_of_filenames(lol_i, None, ofiles_i, 3)

    def get_data(pp):
        d = pp["data"]
        if isinstance(d, str):
            arr = torch.from_numpy(np.load(d)); os.remove(d); return arr
        return d

    for pm, pi in zip(it_m, it_i):
        case = os.path.basename(pm["ofile"])
        assert case == os.path.basename(pi["ofile"]), "iterator order mismatch"
        print(f"\n[ens-unc] {case}  ({len(args.folds)} folds × 2 families, mirror TTA)")

        med_mean, med_ent, med_sq, med_segs = family_mean_and_entropy(
            pred_med, get_data(pm), pm["data_properties"], args.save_members)
        iso_mean, iso_ent, iso_sq, iso_segs = family_mean_and_entropy(
            pred_iso, get_data(pi), pi["data_properties"], args.save_members)

        # ── derive scalar maps (full original geometry) ─────────────────────────
        grand_mean = 0.5 * (med_mean + iso_mean)          # 8-member mean (4+4, equal weight)
        entropy_grand = entropy(grand_mean, axis=0)
        aleatoric = 0.5 * (med_ent + iso_ent)             # mean per-member entropy
        epistemic = np.clip(entropy_grand - aleatoric, 0.0, None).astype(np.float32)
        entropy_median = entropy(med_mean, axis=0)
        lc_median = (1.0 - med_mean.max(axis=0)).astype(np.float32)
        bald_median = np.clip(entropy_median - med_ent, 0.0, None).astype(np.float32)
        # ISO's own consensus uncertainty. Earlier runs saved only `bald_iso`,
        # from which H(iso_mean) cannot be recovered (the subtracted mean per-fold
        # entropy was never stored) — so no symmetric "which family is more
        # confident here" rule was computable. Store both halves this time.
        entropy_iso = entropy(iso_mean, axis=0)
        lc_iso = (1.0 - iso_mean.max(axis=0)).astype(np.float32)
        bald_iso = np.clip(entropy_iso - iso_ent, 0.0, None).astype(np.float32)
        intermodel_jsd = jsd(med_mean, iso_mean, axis=0)
        intermodel_var = fg_max_var_between(med_mean, iso_mean)

        seg_med = med_mean.argmax(axis=0).astype(np.uint8)
        seg_iso = iso_mean.argmax(axis=0).astype(np.uint8)

        # ── PER-CLASS uncertainty (foreground classes 1..4) ─────────────────────
        # 1=pancreas 2=tumor 3=veins 4=arteries. Per class we keep only the two
        # ORTHOGONAL axes that proved useful in the fg-reduced study — one-vs-rest
        # so tumor uncertainty is never masked by vessels:
        #   binent_<cls>  binary entropy of the grand-ensemble class prob (consensus)
        #   epi_<cls>     8-member variance of the class prob (epistemic disagreement)
        #                 Var_c = E_member[p_c^2] - E_member[p_c]^2 via the moment
        #                 sums, averaged over the 8 members as 0.5*(median + iso).
        # The between-model (spacing) signal is dropped: the fg-reduced study showed
        # it is redundant with ensemble disagreement, so we don't carry it here.
        grand_sq = 0.5 * (med_sq + iso_sq)                # E_member[p_c^2]
        grand_var = np.clip(grand_sq - grand_mean * grand_mean, 0.0, None)  # [C,*]
        # `prob_tumor` is the GRAND (8-member) tumor probability. The exported
        # segmentation, however, is the Median-only argmax, so any post-hoc rule
        # that re-thresholds `prob_tumor` against that seg silently mixes the two
        # families. Save the family-specific tumor probabilities too, so such a
        # rule can be stated consistently within one family.
        per_class = {"prob_tumor": grand_mean[2].astype(np.float32),
                     "prob_tumor_median": med_mean[2].astype(np.float32),
                     "prob_tumor_iso": iso_mean[2].astype(np.float32)}
        for cls, name in CLASS_NAMES.items():
            per_class[f"binent_{name}"] = binary_entropy(grand_mean[cls])
            per_class[f"epi_{name}"] = grand_var[cls].astype(np.float32)

        # ── crop to Median predicted-fg bbox + margin ───────────────────────────
        orig_shape = np.asarray(seg_med.shape, dtype=np.int32)
        bbox = foreground_bbox(seg_med, args.crop_margin)
        ref_img = sitk.ReadImage(ref_by_case[case])

        maps = dict(
            entropy_grand=entropy_grand, aleatoric=aleatoric, epistemic=epistemic,
            entropy_median=entropy_median, lc_median=lc_median, bald_median=bald_median,
            entropy_iso=entropy_iso, lc_iso=lc_iso,
            bald_iso=bald_iso, intermodel_jsd=intermodel_jsd, intermodel_var=intermodel_var,
            **per_class,
        )
        extra = {}
        if args.save_members:
            # [n_members, z, y, x] uint8 argmax, ordered Median folds then ISO folds.
            extra["member_segs"] = np.stack(
                [crop_zyx(s, bbox) for s in (med_segs + iso_segs)]).astype(np.uint8)
            extra["member_names"] = np.asarray(
                [f"median_f{f}" for f in args.folds] + [f"iso_f{f}" for f in args.folds])
        np.savez_compressed(
            os.path.join(args.output_dir, f"{case}_ensmaps.npz"),
            bbox=np.asarray(bbox, np.int32), orig_shape=orig_shape, **extra,
            **{k: crop_zyx(v, bbox).astype(np.float16) for k, v in maps.items()})
        write_nii(seg_med, os.path.join(args.output_dir, f"{case}.nii.gz"), ref_img)
        write_nii(seg_iso, os.path.join(args.output_dir, f"{case}_iso.nii.gz"), ref_img)
        print(f"  saved ensmaps/seg for {case}  "
              f"(med-iso argmax disagree = {(seg_med != seg_iso).mean():.4f})")

    empty_cache(device)
    print("\nDone.")


if __name__ == "__main__":
    main()
