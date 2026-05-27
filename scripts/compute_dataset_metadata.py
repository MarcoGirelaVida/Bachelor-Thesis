"""
Computes quantitative metadata from NIfTI images and segmentation masks
and merges it into data/metadata/dataset-metadata.json, preserving all
radiologist-annotated fields (type, phase, difficulty, notes).

Label conventions (from dataset.json):
  0 = background, 1 = pancreas, 2 = tumor, 3 = veins, 4 = arteries
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np

DATA_DIR = Path(__file__).parent.parent / "data"
IMAGES_DIR = DATA_DIR / "cropped" / "imagesTr"
LABELS_DIR = DATA_DIR / "cropped" / "labelsTr"
METADATA_PATH = DATA_DIR / "metadata" / "dataset-metadata.json"

LABEL_PANCREAS = 1
LABEL_TUMOR = 2


def compute_metrics(case_id: str) -> dict:
    img = nib.load(IMAGES_DIR / f"{case_id}.nii.gz")
    lbl = nib.load(LABELS_DIR / f"{case_id}.nii.gz")

    spacing = np.array(img.header.get_zooms(), dtype=float)  # mm per voxel
    voxel_vol_ml = float(np.prod(spacing)) / 1000.0  # mm³ → mL

    img_data = img.get_fdata()
    lbl_data = lbl.get_fdata()

    tumor_mask = lbl_data == LABEL_TUMOR
    pancreas_mask = lbl_data == LABEL_PANCREAS

    # Volumes
    tumor_voxels = int(np.sum(tumor_mask))
    pancreas_voxels = int(np.sum(pancreas_mask))
    tumor_volume_ml = round(tumor_voxels * voxel_vol_ml, 2)
    pancreas_volume_ml = round(pancreas_voxels * voxel_vol_ml, 2)
    tumor_pancreas_ratio = (
        round(tumor_volume_ml / pancreas_volume_ml, 3) if pancreas_volume_ml > 0 else None
    )

    # Tumor bounding box and slice span (z = axial slices)
    coords = np.argwhere(tumor_mask)
    if coords.size > 0:
        mins, maxs = coords.min(axis=0), coords.max(axis=0)
        extents = (maxs - mins + 1).astype(float)
        tumor_bbox_mm = [round(extents[i] * spacing[i], 1) for i in range(3)]
        tumor_slice_span = int(extents[2])
    else:
        tumor_bbox_mm = None
        tumor_slice_span = 0

    # HU statistics — tumor vs surrounding pancreas
    mean_tumor_hu = (
        round(float(img_data[tumor_mask].mean()), 1) if tumor_voxels > 0 else None
    )
    mean_pancreas_hu = (
        round(float(img_data[pancreas_mask].mean()), 1) if pancreas_voxels > 0 else None
    )

    # Isotropy: isotropic if in-plane vs through-plane ratio < 1.5
    isotropic = bool(spacing.max() / spacing.min() < 1.5)

    return {
        "voxel_spacing_mm": [round(s, 3) for s in spacing.tolist()],
        "isotropic": isotropic,
        "tumor_volume_ml": tumor_volume_ml,
        "pancreas_volume_ml": pancreas_volume_ml,
        "tumor_pancreas_ratio": tumor_pancreas_ratio,
        "tumor_bbox_mm": tumor_bbox_mm,
        "tumor_slice_span": tumor_slice_span,
        "mean_tumor_hu": mean_tumor_hu,
        "mean_pancreas_hu": mean_pancreas_hu,
    }


def main():
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    cases = sorted(metadata.keys())
    print(f"Processing {len(cases)} cases...")

    for i, case_id in enumerate(cases, 1):
        print(f"  [{i:02d}/{len(cases)}] {case_id}", end="", flush=True)
        try:
            computed = compute_metrics(case_id)
            # Preserve all existing radiologist fields, only add/update computed ones
            metadata[case_id].update(computed)
            print(f"  tumor={computed['tumor_volume_ml']:.1f}mL  "
                  f"pancreas={computed['pancreas_volume_ml']:.1f}mL  "
                  f"ratio={computed['tumor_pancreas_ratio']}")
        except FileNotFoundError as e:
            print(f"  SKIP — {e}")

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nUpdated {METADATA_PATH}")


if __name__ == "__main__":
    main()
