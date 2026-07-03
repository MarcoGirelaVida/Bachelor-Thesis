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
LABEL_VEINS = 3
LABEL_ARTERIES = 4

TISSUES = {
    "pancreas": LABEL_PANCREAS,
    "tumor": LABEL_TUMOR,
    "veins": LABEL_VEINS,
    "arteries": LABEL_ARTERIES,
}


def _hu_stats(img_data: np.ndarray, mask: np.ndarray) -> tuple[float | None, float | None]:
    voxels = img_data[mask]
    if voxels.size == 0:
        return None, None
    return round(float(voxels.mean()), 1), round(float(voxels.var()), 1)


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

    # HU statistics for all labelled tissues
    hu_stats = {}
    for tissue, label_id in TISSUES.items():
        mean_hu, var_hu = _hu_stats(img_data, lbl_data == label_id)
        hu_stats[f"mean_{tissue}_hu"] = mean_hu
        hu_stats[f"var_{tissue}_hu"] = var_hu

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
        **hu_stats,
    }


def print_summary(metadata: dict) -> None:
    import statistics

    tissue_fields = {t: (f"mean_{t}_hu", f"var_{t}_hu") for t in TISSUES}

    # Collect per-tissue values grouped by tumor type and phase
    groups: dict[tuple, dict[str, list]] = {}
    for case in metadata.values():
        key_type = case.get("type", "unknown")
        key_phase = case.get("phase", "unknown")
        key = (key_type, key_phase)
        if key not in groups:
            groups[key] = {t: [] for t in TISSUES}
        for tissue, (mean_field, _) in tissue_fields.items():
            v = case.get(mean_field)
            if v is not None:
                groups[key][tissue].append(v)

    # Dataset-wide aggregates (all cases pooled)
    all_vals: dict[str, list] = {t: [] for t in TISSUES}
    for case in metadata.values():
        for tissue, (mean_field, _) in tissue_fields.items():
            v = case.get(mean_field)
            if v is not None:
                all_vals[tissue].append(v)

    print("\n── Dataset-wide HU summary (mean ± std across cases) ─────────────────")
    header = f"{'Tissue':<12}" + "".join(f"{'mean HU':>10}{'std HU':>10}")
    print(f"{'Tissue':<12}{'mean HU':>10}{'std HU':>10}{'n cases':>9}")
    print("-" * 41)
    for tissue, vals in all_vals.items():
        if vals:
            print(f"{tissue:<12}{statistics.mean(vals):>10.1f}{statistics.stdev(vals):>10.1f}{len(vals):>9}")

    print("\n── HU per tissue × tumor type × CT phase ─────────────────────────────")
    type_phases = sorted(groups.keys())
    for tissue in TISSUES:
        print(f"\n  {tissue.upper()}")
        print(f"  {'Type':<22}{'Phase':<12}{'mean HU':>10}{'std HU':>10}{'n':>5}")
        print("  " + "-" * 59)
        for (ttype, phase) in type_phases:
            vals = groups[(ttype, phase)][tissue]
            if vals:
                std = statistics.stdev(vals) if len(vals) > 1 else 0.0
                print(f"  {ttype:<22}{phase:<12}{statistics.mean(vals):>10.1f}{std:>10.1f}{len(vals):>5}")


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
            hu_str = "  ".join(
                f"{t}={computed[f'mean_{t}_hu']}HU"
                for t in TISSUES
                if computed.get(f"mean_{t}_hu") is not None
            )
            print(f"  {hu_str}")
        except FileNotFoundError as e:
            print(f"  SKIP — {e}")

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nUpdated {METADATA_PATH}")
    print_summary(metadata)


if __name__ == "__main__":
    main()
