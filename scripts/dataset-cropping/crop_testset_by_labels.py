#!/usr/bin/env python3
"""
crop_testset_by_labels.py
=========================
Diagnostic experiment: label-crop the HELD-OUT TEST set exactly like
Dataset003 was cropped (label foreground bbox + padding), so the DS003
model can be run under a matched field-of-view instead of full 512x512.

⚠️  This uses the ground-truth test labels to define the crop bounding box,
    which is oracle information not available in real deployment. It measures
    the UPPER BOUND of what FOV-matching could give DS003 — a clean isolation
    of the train/test FOV-mismatch effect, not a deployable pipeline.

Reuses the identical crop logic from crop_dataset_by_labels.py (padding=30).

Outputs (under experiments/nnunet/labelcrop_test/):
  images/  rtumXXX_0000.nii.gz   (cropped, nnUNet channel-suffixed, ready to predict)
  labels/  rtumXXX.nii.gz        (cropped GT, for evaluation in the same space)
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_IMAGES = PROJECT_ROOT / "data" / "raw" / "imagesTs"
RAW_LABELS = PROJECT_ROOT / "data" / "raw" / "labelsTs"

OUT_ROOT   = PROJECT_ROOT / "experiments" / "nnunet" / "labelcrop_test"
OUT_IMAGES = OUT_ROOT / "images"
OUT_LABELS = OUT_ROOT / "labels"


def get_foreground_bbox(label_data: np.ndarray):
    fg = np.where(label_data > 0)
    if len(fg[0]) == 0:
        raise ValueError("Label has no foreground voxels (all zeros)")
    bb_min = [int(fg[i].min()) for i in range(label_data.ndim)]
    bb_max = [int(fg[i].max()) for i in range(label_data.ndim)]
    return bb_min, bb_max


def pad_bbox(bb_min, bb_max, shape, padding: int):
    lo = [max(0, bb_min[i] - padding) for i in range(len(shape))]
    hi = [min(shape[i], bb_max[i] + 1 + padding) for i in range(len(shape))]
    return lo, hi


def crop_nifti(nii, lo, hi, is_label=False):
    data = nii.get_fdata(dtype=np.float32)
    if is_label:
        data = np.round(data).astype(np.int16)
    slices = tuple(slice(lo[i], hi[i]) for i in range(data.ndim))
    cropped = data[slices]
    affine = nii.affine.copy()
    new_origin = affine[:3, :3] @ np.array(lo, dtype=float) + affine[:3, 3]
    new_affine = affine.copy()
    new_affine[:3, 3] = new_origin
    return nib.Nifti1Image(cropped, new_affine)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--padding", type=int, default=30)
    args = ap.parse_args()

    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_LABELS.mkdir(parents=True, exist_ok=True)

    case_ids = sorted(p.name.replace(".nii.gz", "") for p in RAW_LABELS.glob("*.nii.gz"))
    print(f"Cropping {len(case_ids)} test cases with padding={args.padding}\n")

    shapes = []
    for i, cid in enumerate(case_ids, 1):
        label_nii = nib.load(RAW_LABELS / f"{cid}.nii.gz")
        img_nii   = nib.load(RAW_IMAGES / f"{cid}.nii.gz")
        label_data = label_nii.get_fdata(dtype=np.float32)
        bb_min, bb_max = get_foreground_bbox(label_data)
        lo, hi = pad_bbox(bb_min, bb_max, label_data.shape, args.padding)
        crop_shape = [hi[j] - lo[j] for j in range(len(label_data.shape))]
        shapes.append(crop_shape)

        nib.save(crop_nifti(img_nii,   lo, hi, is_label=False), OUT_IMAGES / f"{cid}_0000.nii.gz")
        nib.save(crop_nifti(label_nii, lo, hi, is_label=True),  OUT_LABELS / f"{cid}.nii.gz")
        print(f"  [{i:2d}/{len(case_ids)}] {cid}  {list(label_data.shape)} -> {crop_shape}")

    shapes = np.array(shapes)
    print(f"\nCropped shape stats: mean={shapes.mean(0).round(1)} min={shapes.min(0)} max={shapes.max(0)}")
    print(f"Output: {OUT_ROOT}")


if __name__ == "__main__":
    main()
