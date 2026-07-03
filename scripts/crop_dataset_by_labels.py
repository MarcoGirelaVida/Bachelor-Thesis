#!/usr/bin/env python3
"""
Create Dataset003_PancreasMultilabelLabelCropped by cropping images and labels
using label foreground bounding boxes (+ padding).

Dataset002 (HU-threshold crop) is left completely untouched.
Dataset003 uses tighter crops guided by the label masks — faster preprocessing
and training at the cost of less surrounding anatomical context.

For each case in data/raw/imagesTr + data/raw/labelsTr:
  1. Compute the bounding box of all non-zero label voxels
  2. Expand by --padding voxels on each side (clipped to image bounds)
  3. Crop image and label to that box, updating the NIfTI affine/origin
  4. Save into nnUNet_raw/Dataset003_PancreasMultilabelLabelCropped/

Usage:
    bin/pixi run python scripts/crop_dataset_by_labels.py [--padding 30] [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_IMAGES = PROJECT_ROOT / "data" / "raw" / "imagesTr"
RAW_LABELS = PROJECT_ROOT / "data" / "raw" / "labelsTr"

DS003_ROOT   = (PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_raw" /
                "Dataset003_PancreasMultilabelLabelCropped")
DS003_IMAGES = DS003_ROOT / "imagesTr"
DS003_LABELS = DS003_ROOT / "labelsTr"

DATASET_JSON = {
    "channel_names": {"0": "CT"},
    "labels": {
        "background": 0,
        "pancreas": 1,
        "tumor": 2,
        "veins": 3,
        "arteries": 4,
    },
    "numTraining": 88,
    "file_ending": ".nii.gz",
    "name": "Dataset003_PancreasMultilabelLabelCropped",
    "description": (
        "Multi-label 3D pancreatic CT segmentation (private UGR/hospital dataset). "
        "5 classes: background, pancreas, tumor, veins, arteries. "
        "Pre-cropped using label foreground bounding boxes + 30-voxel padding "
        "via scripts/crop_dataset_by_labels.py. "
        "Compare with Dataset002 (HU-threshold crop) to assess context impact."
    ),
    "reference": "TFG \u2014 Marco Girela Vida, Universidad de Granada",
    "licence": "Private \u2014 not publicly distributable",
    "release": "1.0",
}


# ── Core crop logic ───────────────────────────────────────────────────────────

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


def crop_nifti(nii: nib.Nifti1Image, lo, hi, is_label: bool = False) -> nib.Nifti1Image:
    data = nii.get_fdata(dtype=np.float32)
    if is_label:
        # get_fdata() applies NIfTI scl_slope/scl_inter, which can produce values
        # like 2.9999... instead of 3. Round and cast to avoid truncation errors
        # during nnUNet preprocessing (int16 cast would map 2.9999 → 2, not 3).
        data = np.round(data).astype(np.int16)
    slices = tuple(slice(lo[i], hi[i]) for i in range(data.ndim))
    cropped = data[slices]

    affine = nii.affine.copy()
    new_origin = affine[:3, :3] @ np.array(lo, dtype=float) + affine[:3, 3]
    new_affine = affine.copy()
    new_affine[:3, 3] = new_origin

    # Don't pass original header for labels — it may carry the wrong scl_slope
    return nib.Nifti1Image(cropped, new_affine)


def process_case(case_id: str, padding: int, dry_run: bool) -> dict:
    img_path   = RAW_IMAGES / f"{case_id}.nii.gz"
    label_path = RAW_LABELS / f"{case_id}.nii.gz"

    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Label not found: {label_path}")

    label_nii  = nib.load(label_path)
    label_data = label_nii.get_fdata(dtype=np.float32)

    bb_min, bb_max = get_foreground_bbox(label_data)
    lo, hi = pad_bbox(bb_min, bb_max, label_data.shape, padding)

    orig_shape = list(label_data.shape)
    crop_shape = [hi[i] - lo[i] for i in range(len(orig_shape))]

    if not dry_run:
        img_nii = nib.load(img_path)
        cropped_img   = crop_nifti(img_nii,   lo, hi, is_label=False)
        cropped_label = crop_nifti(label_nii, lo, hi, is_label=True)

        DS003_IMAGES.mkdir(parents=True, exist_ok=True)
        DS003_LABELS.mkdir(parents=True, exist_ok=True)

        # nnUNet requires _0000 channel suffix for images
        nib.save(cropped_img,   DS003_IMAGES / f"{case_id}_0000.nii.gz")
        nib.save(cropped_label, DS003_LABELS / f"{case_id}.nii.gz")

    return {"case_id": case_id, "orig_shape": orig_shape, "crop_shape": crop_shape}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create Dataset003 (label-cropped) from data/raw/. "
            "Dataset002 (HU-threshold crop) is left untouched."
        )
    )
    parser.add_argument(
        "--padding", type=int, default=30,
        help="Voxels of padding added on each side of the label bbox (default: 30)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print sizes without writing any files"
    )
    args = parser.parse_args()

    case_ids = sorted(
        p.name.replace(".nii.gz", "")
        for p in RAW_LABELS.iterdir()
        if p.name.endswith(".nii.gz")
    )
    if not case_ids:
        print(f"[ERROR] No cases found in {RAW_LABELS}")
        sys.exit(1)

    prefix = "DRY RUN — " if args.dry_run else ""
    print(f"{prefix}Cropping {len(case_ids)} cases with padding={args.padding}")
    if not args.dry_run:
        print(f"Output: {DS003_ROOT}")
    print()

    stats, failed = [], []
    for i, case_id in enumerate(case_ids, 1):
        try:
            s = process_case(case_id, args.padding, dry_run=args.dry_run)
            stats.append(s)
            print(f"  [{i:3d}/{len(case_ids)}] {case_id}  "
                  f"{s['orig_shape']} → {s['crop_shape']}")
        except Exception as e:
            print(f"  [{i:3d}/{len(case_ids)}] {case_id}  ERROR: {e}")
            failed.append(case_id)

    print()
    if failed:
        print(f"[WARN] {len(failed)} case(s) failed: {failed}")

    shapes      = np.array([s["crop_shape"] for s in stats])
    orig_shapes = np.array([s["orig_shape"]  for s in stats])
    print("Cropped shape stats (X × Y × Z):")
    print(f"  mean : {shapes.mean(axis=0).round(1)}")
    print(f"  max  : {shapes.max(axis=0)}")
    print(f"  min  : {shapes.min(axis=0)}")

    orig_vol  = orig_shapes.prod(axis=1).mean()
    crop_vol  = shapes.prod(axis=1).mean()
    reduction = (1 - crop_vol / orig_vol) * 100
    print(f"\nMean volume reduction: {reduction:.1f}%  "
          f"({orig_vol/1e6:.2f}M → {crop_vol/1e6:.2f}M voxels avg)")

    if args.dry_run:
        print("\n[DRY RUN] No files written. Remove --dry-run to apply.")
        return

    # Write dataset.json
    ds_json_path = DS003_ROOT / "dataset.json"
    DATASET_JSON["numTraining"] = len(stats)
    with open(ds_json_path, "w") as f:
        json.dump(DATASET_JSON, f, indent=4)
    print(f"\nWrote {ds_json_path}")

    print("\nDone. Next steps:")
    print("  export nnUNet_raw=experiments/nnunet/nnUNet_raw")
    print("  export nnUNet_preprocessed=experiments/nnunet/nnUNet_preprocessed")
    print("  export nnUNet_results=experiments/nnunet/nnUNet_results")
    print("  bin/pixi run nnUNetv2_plan_experiment -d 3")
    print("  bin/pixi run nnUNetv2_plan_experiment -d 3 -pl nnUNetPlannerResEncL")
    print("  bin/pixi run nnUNetv2_preprocess -d 3 -c 3d_fullres -np 8")


if __name__ == "__main__":
    main()
