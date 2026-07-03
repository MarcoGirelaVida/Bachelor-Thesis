"""
predict_with_uncertainty.py
===========================
Uncertainty-aware nnU-Net inference for a single trained model + checkpoint.

Goal: produce per-case maps that tell a doctor **where to focus correction
effort** on the model output. We compute several complementary uncertainty
signals by perturbing the input in different ways and measuring how much the
prediction wobbles, then fold them into one boundary-weighted "focus score".

Perturbation axes (each probes a different failure mode):

  1. Geometric  -> the 8 mirror/flip orientations nnU-Net normally averages for
     TTA. Variance across them = sensitivity to image chirality/orientation.
     Computed in PROBABILITY space across the 8 softmax volumes  (aug_var).

  2. Context    -> overlapping sliding-window patches at each voxel. Variance
     across them = sensitivity to surrounding context. Computed online in
     LOGIT space via Var(X)=E[X^2]-E[X]^2 during the identity-orientation
     sliding window  (patch_var). Logit space is intentional: it does not
     saturate for confident voxels the way probability space does.

  3. Appearance/resolution -> intensity (contrast/noise) and low-resolution
     perturbations of the normalized volume, mirroring the kind of corruption
     DA5 trains against and real scanner/protocol variability. Variance across
     them = sensitivity to appearance. Computed in PROBABILITY space  (app_var).

All variance maps are kept PER CLASS (background + 4 foreground) so tumor can be
analysed separately from vessels — nothing is collapsed before saving.

Focus score: each signal is foreground-reduced, robustly normalized (global 99th
pct) and averaged into one [0,1] volume. By default it makes NO spatial
assumption — a good uncertainty estimator should already be ~0 in confident
interiors, so high uncertainty far from any contour is left visible because it is
itself diagnostic (noisy/miscalibrated estimator, or a confidently-wrong region).
An OPTIONAL boundary-distance weight exp(-d/tau) is available (boundary_tau>0) but
off by default. The distance-to-predicted-contour map is always saved so the
uncertainty-vs-boundary relationship can be measured, not imposed. The raw
per-class maps are saved too, so a validated combination (e.g. a logistic-
regression focus model fit against val-set errors) can be re-derived downstream
without re-running inference.

All heavy outputs are CROPPED to the predicted-foreground bounding box + a margin
(the pancreas/vessels fill a tiny part of a full-body scan, so this is ~10x
smaller). The crop `bbox` (array order z0,z1,y0,y1,x0,x1) and full `orig_shape`
are stored in the npz files, and the cropped .nii.gz keep correct world geometry
(origin shifted) so they still overlay on the original CT. The segmentation is
saved full-size as the geometry anchor.

Outputs per case (under <output_dir>/):
  rtumXXX_augstack.npz   uint8   [8, C, z, y, x] cropped 8 mirror softmaxes
                         (decode prob = softmax/scale, scale=255) + bbox, orig_shape
  rtumXXX_maps.npz       float16 aug_var/patch_var/app_var (each [C,z,y,x] cropped)
                         + boundary_dist [z,y,x] + bbox + orig_shape
  rtumXXX_focus.nii.gz   float32 combined focus score [0,1] (cropped)
  rtumXXX.nii.gz         uint8   argmax of the 8-aug mean, FULL size (= simple TTA)

(Per-signal uncertainty .nii.gz are not written by default — they are max-over-fg
reductions of maps.npz; regenerate on demand. The combined focus.nii.gz is kept
as the clinical overlay.)

Usage
-----
  bin/pixi run python scripts/predict_with_uncertainty.py \
      --model_dir  experiments/nnunet/nnUNet_results/Dataset003_.../TRAINER__PLANS__3d_fullres \
      --fold       0 \
      --checkpoint checkpoint_final \
      --input_dir  <staging dir with rtumXXX_0000.nii.gz> \
      --output_dir experiments/nnunet/uncertainty/.../test \
      --step_size  0.25 \
      --appearance_tta 4 \
      --boundary_tau 3.0
"""

import argparse
import itertools
import os
import sys
from pathlib import Path
from queue import Queue
from threading import Thread

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from tqdm import tqdm

try:
    from scipy.ndimage import distance_transform_edt
    _HAVE_SCIPY = True
except Exception:                       # pragma: no cover
    _HAVE_SCIPY = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.export_prediction import (
    convert_predicted_logits_to_segmentation_with_correct_shape,
)
from nnunetv2.utilities.helpers import empty_cache
from nnunetv2.inference.sliding_window_prediction import compute_gaussian


# ── The 8 mirror orientations: every subset of spatial axes (0, 1, 2) ──────────
def _all_mirror_configs(allowed_axes):
    axes = sorted(allowed_axes)
    configs = []
    for r in range(len(axes) + 1):
        configs.extend(itertools.combinations(axes, r))
    return configs  # e.g. [(), (0,), (1,), (2,), (0,1), (0,2), (1,2), (0,1,2)]


# ── Boundary mask of a label map: voxels straddling any label change ───────────
def _boundary_mask(seg):
    """seg: integer ndarray. Returns bool mask of voxels on either side of a
    label change along any axis (outer + inter-class contours)."""
    b = np.zeros(seg.shape, dtype=bool)
    for ax in range(seg.ndim):
        sl0 = [slice(None)] * seg.ndim
        sl1 = [slice(None)] * seg.ndim
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        change = seg[tuple(sl1)] != seg[tuple(sl0)]
        b[tuple(sl0)] |= change
        b[tuple(sl1)] |= change
    return b


class UncertaintyPredictor(nnUNetPredictor):
    """nnUNetPredictor that exposes per-augmentation softmaxes + variance maps."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._track_patch_var = False
        self._last_patch_var = None  # stashed logit-space patch variance (internal res)

    # ── Override sliding window to optionally accumulate sum-of-squares ─────────
    @torch.inference_mode()
    def _internal_predict_sliding_window_return_logits(self, data, slicers, do_on_device=True):
        if not self._track_patch_var:
            return super()._internal_predict_sliding_window_return_logits(data, slicers, do_on_device)

        # Replica of the base method with an extra weighted sum-of-squares
        # accumulator so we can compute per-voxel variance across overlapping
        # patches: Var(X) = E[X^2] - E[X]^2  (weights = Gaussian importance map).
        predicted_logits = n_predictions = predicted_logits_sq = prediction = gaussian = workon = None
        results_device = self.device if do_on_device else torch.device('cpu')

        def producer(d, slh, q):
            for s in slh:
                q.put((torch.clone(d[s][None], memory_format=torch.contiguous_format).to(self.device), s))
            q.put('end')

        try:
            empty_cache(self.device)
            data = data.to(results_device)
            queue = Queue(maxsize=2)
            t = Thread(target=producer, args=(data, slicers, queue))
            t.start()

            predicted_logits = torch.zeros((self.label_manager.num_segmentation_heads, *data.shape[1:]),
                                           dtype=torch.half, device=results_device)
            predicted_logits_sq = torch.zeros_like(predicted_logits)
            n_predictions = torch.zeros(data.shape[1:], dtype=torch.half, device=results_device)

            if self.use_gaussian:
                gaussian = compute_gaussian(tuple(self.configuration_manager.patch_size), sigma_scale=1. / 8,
                                            value_scaling_factor=10, device=results_device)
            else:
                gaussian = 1

            # Accumulate the Gaussian-weighted first and second moments of the raw
            # patch logits x:  sum(w*x) and sum(w*x^2), plus sum(w). The weighted
            # variance is then  Var_w(x) = sum(w*x^2)/sum(w) - (sum(w*x)/sum(w))^2.
            with tqdm(desc=None, total=len(slicers), disable=not self.allow_tqdm) as pbar:
                while True:
                    item = queue.get()
                    if item == 'end':
                        queue.task_done()
                        break
                    workon, sl = item
                    prediction = self._internal_maybe_mirror_and_predict(workon)[0].to(results_device)
                    if self.use_gaussian:
                        predicted_logits[sl] += prediction * gaussian
                        predicted_logits_sq[sl] += (prediction * prediction) * gaussian
                        n_predictions[sl[1:]] += gaussian
                    else:
                        predicted_logits[sl] += prediction
                        predicted_logits_sq[sl] += prediction * prediction
                        n_predictions[sl[1:]] += 1
                    queue.task_done()
                    pbar.update()
            queue.join()

            mean = torch.div(predicted_logits, n_predictions)        # sum(w*x)/sum(w)
            mean_sq = torch.div(predicted_logits_sq, n_predictions)  # sum(w*x^2)/sum(w)
            patch_var = torch.clamp(mean_sq - mean * mean, min=0)    # weighted Var_w(x) >= 0
            self._last_patch_var = patch_var.float().cpu().numpy()

            if torch.any(torch.isinf(predicted_logits)):
                raise RuntimeError('Encountered inf in predicted array.')
        except Exception as e:
            del predicted_logits, n_predictions, predicted_logits_sq, prediction, gaussian, workon
            empty_cache(self.device)
            empty_cache(results_device)
            raise e
        # Return the *mean* logits (same as base) so downstream is unchanged.
        return mean

    # ── One full-volume sliding-window pass (CPU logits, identity geometry) ─────
    @torch.inference_mode()
    def _predict_full_logits(self, x, track_patch_var=False):
        """x: (C, X, Y, Z) tensor. Returns CPU logits (num_classes, X, Y, Z)."""
        self._track_patch_var = track_patch_var
        # The base predict_sliding_window_return_logits leaves results on the
        # compute device; the downstream resampling/export expects CPU.
        logits = self.predict_sliding_window_return_logits(x).to('cpu')
        self._track_patch_var = False
        return logits

    # ── One full-volume prediction for a given mirror orientation ──────────────
    @torch.inference_mode()
    def _predict_one_orientation(self, data, flip_axes, track_patch_var):
        """data: (C, X, Y, Z) preprocessed tensor. flip_axes: spatial axes subset.
        Returns logits (num_classes, X, Y, Z) in the ORIGINAL (unflipped) frame."""
        spatial_dims = [a + 1 for a in flip_axes]  # +1: data is (C, X, Y, Z)
        x = torch.flip(data, spatial_dims) if flip_axes else data
        logits = self._predict_full_logits(x, track_patch_var=track_patch_var)
        if flip_axes:
            logits = torch.flip(logits, spatial_dims)
        # patch variance is only ever tracked on the identity orientation, so no
        # flip-back of self._last_patch_var is needed.
        return logits

    # ── Appearance / resolution perturbations on the normalized volume ─────────
    @staticmethod
    def _appearance_perturbations(n, generator):
        """Return up to n (name, fn) perturbations acting on a normalized
        (C, X, Y, Z) tensor. nnU-Net CT data is z-scored (~zero mean), so
        multiplicative contrast and additive noise are well defined, and a
        downsample->upsample round-trip simulates a lower acquisition resolution
        (the same SimulateLowResolution corruption DA5 trains against)."""
        def contrast(c):
            return lambda x: x * c
        def noise(sigma):
            return lambda x: x + sigma * torch.randn(x.shape, generator=generator,
                                                      dtype=x.dtype, device=x.device)
        def lowres(factor):
            def fn(x):
                orig = x.shape[1:]
                down = [max(1, int(round(s * factor))) for s in orig]
                xb = x[None]  # (1, C, X, Y, Z)
                d = F.interpolate(xb, size=down, mode='trilinear', align_corners=False)
                u = F.interpolate(d, size=orig, mode='trilinear', align_corners=False)
                return u[0]
            return fn
        pool = [
            ('contrast_lo', contrast(0.75)),
            ('contrast_hi', contrast(1.25)),
            ('lowres_0.5',  lowres(0.5)),
            ('noise_0.1',   noise(0.1)),
            ('lowres_0.67', lowres(0.67)),
            ('noise_0.2',   noise(0.2)),
        ]
        return pool[:max(0, n)]

    # ── Resample a logit-space map to original geometry (no softmax) ───────────
    def _resample_logit_map_to_original(self, arr, properties):
        """arr: (C, X, Y, Z) numpy/tensor at internal resolution. Returns numpy at
        original (shape_before_cropping) geometry, transposed back. Geometric
        resample only (used for the patch-variance map)."""
        pm, cm, lm = self.plans_manager, self.configuration_manager, self.label_manager
        spacing_transposed = [properties['spacing'][i] for i in pm.transpose_forward]
        current_spacing = cm.spacing if len(cm.spacing) == \
            len(properties['shape_after_cropping_and_before_resampling']) else \
            [spacing_transposed[0], *cm.spacing]
        resampled = cm.resampling_fn_probabilities(
            arr,
            properties['shape_after_cropping_and_before_resampling'],
            current_spacing,
            [properties['spacing'][i] for i in pm.transpose_forward])
        reverted = lm.revert_cropping_on_probabilities(
            torch.as_tensor(resampled),
            properties['bbox_used_for_cropping'],
            properties['shape_before_cropping']).cpu().numpy()
        reverted = reverted.transpose([0] + [i + 1 for i in pm.transpose_backward])
        return reverted

    # ── Predicted-foreground bounding box (array order, max exclusive) ─────────
    @staticmethod
    def _foreground_bbox(seg, margin):
        """seg: (Z, Y, X) int. Returns (z0,z1,y0,y1,x0,x1) tightly bounding the
        predicted foreground, expanded by `margin` voxels and clipped to the
        volume. Falls back to the whole volume if nothing is predicted."""
        fg = np.argwhere(seg > 0)
        if fg.size == 0:
            return (0, seg.shape[0], 0, seg.shape[1], 0, seg.shape[2])
        lo = fg.min(axis=0)
        hi = fg.max(axis=0) + 1
        z0, y0, x0 = (np.maximum(lo - margin, 0)).astype(int)
        z1, y1, x1 = (np.minimum(hi + margin, seg.shape)).astype(int)
        return (z0, z1, y0, y1, x0, x1)

    @staticmethod
    def _crop_zyx(arr, bbox):
        """Crop the trailing 3 (Z, Y, X) dims of an array by an array-order bbox."""
        z0, z1, y0, y1, x0, x1 = bbox
        return arr[..., z0:z1, y0:y1, x0:x1]

    # ── Distance from every voxel to the nearest predicted contour ─────────────
    @staticmethod
    def _boundary_distance(seg):
        """seg: (Z, Y, X) int prediction. Returns float32 Euclidean distance to
        the nearest predicted label boundary (0 on a contour, growing away from
        it; +inf if the case has no contour at all). Saved for analysis so the
        relationship 'uncertainty vs distance-to-boundary' can be measured rather
        than assumed — high uncertainty far from any contour is itself diagnostic
        (a noisy/miscalibrated estimator, or a confidently-wrong region)."""
        bmask = _boundary_mask(seg.astype(np.int16))
        if _HAVE_SCIPY and bmask.any():
            return distance_transform_edt(~bmask).astype(np.float32)
        return np.full(seg.shape, np.inf, np.float32)

    # ── Combine signals into one focus score (no a-priori spatial assumption) ──
    @staticmethod
    def _build_focus_score(signals, bdist, tau):
        """signals: list of (C, Z, Y, X) maps. Each is reduced over foreground
        classes (1..C-1), robustly normalized by its global 99th percentile, and
        averaged. The combination makes NO spatial assumption by default so a
        well/poorly-localized estimator can be judged on its own merits.

        tau > 0 optionally applies a boundary-distance weight exp(-bdist/tau);
        this is OFF by default (tau<=0) because down-weighting non-contour voxels
        would also hide missed structures (false negatives have no predicted
        contour) and spurious interior uncertainty — exactly the things worth
        seeing. Returns (Z, Y, X) float32 in [0, 1]."""
        norm = []
        for m in signals:
            if m is None:
                continue
            s = (m[1:].max(axis=0) if m.shape[0] > 1 else m[0]).astype(np.float32)
            ref = s[np.isfinite(s)]
            p99 = np.percentile(ref, 99) if ref.size else 0.0
            s = np.clip(s / p99, 0.0, 1.0) if p99 > 0 else np.zeros_like(s)
            norm.append(s)
        combined = np.mean(np.stack(norm, axis=0), axis=0) if norm \
            else np.zeros(bdist.shape, np.float32)
        if tau and tau > 0:
            combined = combined * np.exp(-bdist / max(tau, 1e-3)).astype(np.float32)
        return combined.astype(np.float32)

    # ── Full per-case routine ──────────────────────────────────────────────────
    @torch.inference_mode()
    def predict_case_with_uncertainty(self, data, properties, case_id, output_dir,
                                      ref_image_path, appearance_tta=4, boundary_tau=0.0,
                                      crop_margin=32):
        os.makedirs(output_dir, exist_ok=True)
        ref_img = sitk.ReadImage(ref_image_path)

        def to_prob(logits):
            _, probs = convert_predicted_logits_to_segmentation_with_correct_shape(
                logits, self.plans_manager, self.configuration_manager,
                self.label_manager, properties, return_probabilities=True)
            return probs.astype(np.float16)

        # 1) Geometric: 8 mirror orientations (+ patch variance on identity) ─────
        configs = _all_mirror_configs(self.allowed_mirroring_axes)  # 8 for 3D
        prob_volumes = []
        patch_var_logit = None
        for i, cfg in enumerate(configs):
            track = (i == 0)  # patch variance only on the identity orientation
            logits = self._predict_one_orientation(data, cfg, track_patch_var=track)
            prob_volumes.append(to_prob(logits))
            if track:
                patch_var_logit = self._resample_logit_map_to_original(
                    self._last_patch_var, properties).astype(np.float32)
            del logits

        aug_stack = np.stack(prob_volumes, axis=0)             # [8, C, *orig] fp16
        mean_prob = aug_stack.astype(np.float32).mean(axis=0)  # [C, *orig]
        aug_var = aug_stack.astype(np.float32).var(axis=0)     # [C, *orig] prob space
        seg_mean = mean_prob.argmax(axis=0).astype(np.uint8)   # simple-TTA segmentation
        del prob_volumes, mean_prob

        # 2) Appearance / resolution TTA (identity geometry, no flip-back) ───────
        app_var = None
        perts = self._appearance_perturbations(appearance_tta,
                                               torch.Generator().manual_seed(0))
        if perts:
            app_volumes = []
            for name, fn in perts:
                logits = self._predict_full_logits(fn(data), track_patch_var=False)
                app_volumes.append(to_prob(logits))
                del logits
            app_var = np.stack(app_volumes, axis=0).astype(np.float32).var(axis=0)
            del app_volumes

        # 3) Crop everything to the predicted-foreground bbox + margin ──────────
        # The pancreas/vessels occupy a tiny part of a full-body scan; storing
        # full 512^2 volumes is ~10x wasteful. Distances/variances are computed
        # on the full volume first, then cropped, so values near the crop edge
        # are still correct. The bbox + original shape are saved so any map can
        # be placed back into the full image downstream.
        orig_shape = np.asarray(seg_mean.shape, dtype=np.int32)   # (Z, Y, X)
        bbox = self._foreground_bbox(seg_mean, crop_margin)
        bdist_full = self._boundary_distance(seg_mean)

        aug_stack_c = self._crop_zyx(aug_stack, bbox)
        aug_var_c = self._crop_zyx(aug_var, bbox)
        patch_var_c = self._crop_zyx(patch_var_logit, bbox) if patch_var_logit is not None else None
        app_var_c = self._crop_zyx(app_var, bbox) if app_var is not None else None
        bdist_c = self._crop_zyx(bdist_full, bbox)

        # 4) Focus score on the cropped region (normalization scoped to the ROI) ─
        # Distance to the predicted contour is saved (not imposed by default) so
        # the uncertainty-vs-boundary relationship can be measured downstream.
        focus_c = self._build_focus_score(
            [aug_var_c, patch_var_c, app_var_c], bdist_c, boundary_tau)

        # ── Save (cropped heavy maps; full-size seg as the geometry anchor) ──────
        # The raw per-orientation softmaxes are quantized to uint8 (prob*255):
        # decode with softmax/255.0. This halves the heaviest file and 8-bit
        # resolution (~0.004) is ample for subpart agreement/entropy experiments.
        # The variance maps below are computed in fp32 BEFORE quantization, so
        # they keep full precision (stored fp16) and are unaffected.
        aug_stack_u8 = np.clip(np.rint(aug_stack_c.astype(np.float32) * 255.0),
                               0, 255).astype(np.uint8)
        np.savez_compressed(os.path.join(output_dir, f'{case_id}_augstack.npz'),
                            softmax=aug_stack_u8, scale=np.float32(255.0),
                            bbox=np.asarray(bbox, np.int32), orig_shape=orig_shape)
        np.savez_compressed(
            os.path.join(output_dir, f'{case_id}_maps.npz'),
            aug_var=aug_var_c.astype(np.float16),
            patch_var=(patch_var_c.astype(np.float16) if patch_var_c is not None else np.zeros(0, np.float16)),
            app_var=(app_var_c.astype(np.float16) if app_var_c is not None else np.zeros(0, np.float16)),
            boundary_dist=bdist_c.astype(np.float16),
            bbox=np.asarray(bbox, np.int32), orig_shape=orig_shape)
        # Full-size segmentation (clinical anchor) + combined focus overlay only.
        # Per-signal maps live in maps.npz; regenerate a .nii.gz on demand if needed.
        self._write_nii(seg_mean, os.path.join(output_dir, f'{case_id}.nii.gz'), ref_img)
        self._write_nii(focus_c, os.path.join(output_dir, f'{case_id}_focus.nii.gz'), ref_img, bbox)

    # ── Small NIfTI writers (geometry from a reference SimpleITK image) ──────────
    @staticmethod
    def _write_nii(arr_zyx, path, ref_img, bbox=None):
        # nnU-Net arrays are already in SimpleITK (z, y, x) order — read_images does
        # GetArrayFromImage with no transpose and write_seg does GetImageFromArray
        # with no transpose. With a bbox the array is a crop, so we keep the
        # reference spacing/direction but shift the origin to the crop's physical
        # start so it still overlays correctly on the original CT.
        img = sitk.GetImageFromArray(np.ascontiguousarray(arr_zyx))
        if bbox is None:
            img.CopyInformation(ref_img)
        else:
            z0, _, y0, _, x0, _ = bbox
            img.SetSpacing(ref_img.GetSpacing())
            img.SetDirection(ref_img.GetDirection())
            img.SetOrigin(ref_img.TransformIndexToPhysicalPoint([int(x0), int(y0), int(z0)]))
        sitk.WriteImage(img, path)

    def _write_map_per_class(self, arr_czyx, path, ref_img, bbox=None):
        """Save a [C, Z, Y, X] map collapsed to the max over foreground classes
        (1..C-1) as a single-channel uncertainty volume for easy CT overlay.
        Per-class data is preserved separately in <case>_maps.npz."""
        if arr_czyx is None:
            return
        fg = arr_czyx[1:] if arr_czyx.shape[0] > 1 else arr_czyx
        collapsed = fg.max(axis=0).astype(np.float32)  # (Z, Y, X)
        self._write_nii(collapsed, path, ref_img, bbox)


# ── Driver ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Uncertainty-aware nnU-Net inference.")
    ap.add_argument("--model_dir", required=True, help="…/TRAINER__PLANS__CONFIG dir")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--checkpoint", default="checkpoint_final", help="name without .pth")
    ap.add_argument("--input_dir", required=True, help="staging dir with rtumXXX_0000.nii.gz")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--step_size", type=float, default=0.25)
    ap.add_argument("--appearance_tta", type=int, default=4,
                    help="number of appearance/resolution perturbations (0 disables)")
    ap.add_argument("--boundary_tau", type=float, default=0.0,
                    help="OPTIONAL boundary-distance decay (voxels) for the focus "
                         "score; <=0 (default) keeps the score spatially unbiased "
                         "so non-contour uncertainty stays visible/diagnostic")
    ap.add_argument("--crop_margin", type=int, default=32,
                    help="margin (voxels) around the predicted-foreground bbox to "
                         "which heavy outputs are cropped (~10x smaller files)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    predictor = UncertaintyPredictor(
        tile_step_size=args.step_size,
        use_gaussian=True,
        use_mirroring=False,          # we do mirroring manually at volume level
        perform_everything_on_device=(device.type == 'cuda'),
        device=device,
        verbose=False,
        allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(
        args.model_dir, (args.fold,), checkpoint_name=f"{args.checkpoint}.pth")

    # Build input/output lists from the staging folder (no real export — we save ourselves)
    list_of_lists, ofiles, _ = predictor._manage_input_and_output_lists(
        args.input_dir, args.output_dir, None, overwrite=True, part_id=0, num_parts=1,
        save_probabilities=False)
    if len(list_of_lists) == 0:
        print("[WARN] No cases found in input dir; nothing to do.")
        return

    # Map case id -> input image path (used as geometry reference when writing)
    ref_path_by_case = {os.path.basename(of): lol[0] for of, lol in zip(ofiles, list_of_lists)}

    iterator = predictor._internal_get_data_iterator_from_lists_of_filenames(
        list_of_lists, None, ofiles, num_processes=3)

    n_passes = 8 + max(0, args.appearance_tta)
    for preprocessed in iterator:
        data = preprocessed['data']
        if isinstance(data, str):
            delfile = data
            data = torch.from_numpy(np.load(delfile))
            os.remove(delfile)
        props = preprocessed['data_properties']
        case_id = os.path.basename(preprocessed['ofile'])
        print(f"\n[uncertainty] {case_id}  ({n_passes} passes: 8 mirror + "
              f"{max(0, args.appearance_tta)} appearance, step={args.step_size})")
        predictor.predict_case_with_uncertainty(
            data, props, case_id, args.output_dir, ref_path_by_case[case_id],
            appearance_tta=args.appearance_tta, boundary_tau=args.boundary_tau,
            crop_margin=args.crop_margin)
        print(f"  saved augstack(uint8)/maps/focus/seg for {case_id}")

    empty_cache(device)
    print("\nDone.")


if __name__ == "__main__":
    main()
