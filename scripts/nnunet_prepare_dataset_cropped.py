"""
scripts/nnunet_prepare_dataset_cropped.py
=========================================
Converts the project's **pre-cropped** NIfTI files into nnUNetv2 Dataset format.

    Dataset002_PancreasMultilabelCropped
    ├── imagesTr/     ← 74 cases (train + val from train_test_split.json)
    ├── labelsTr/     ← 74 cases
    ├── imagesTs/     ← 14 cases (test from train_test_split.json)
    └── dataset.json

Source data: data/cropped/  (already body-cropped by scripts/crop_dataset.py)
Files are created as **symlinks** — no data is copied.

Why a new dataset (002 vs 001)?
    • 001 (raw data)  → baseline, kept intact for ablation.
    • 002 (cropped)   → this experiment: smaller volumes → larger effective
      patch size at the same VRAM → better context per training step, plus
      nnUNet's automatic background crop now works correctly.

A custom splits_final.json is also written to nnUNet_preprocessed/ so that
fold 0 exactly matches our project's train/val split.

Usage
-----
    pixi run python scripts/nnunet_prepare_dataset_cropped.py
"""

import json
from pathlib import Path

# ─── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Source: pre-cropped data (real files, not symlinks)
CROPPED_DIR    = PROJECT_ROOT / "data" / "cropped"
CROPPED_IMG_TR = CROPPED_DIR / "imagesTr"
CROPPED_LBL_TR = CROPPED_DIR / "labelsTr"
# NOTE: test cases in our split are labelled scans from imagesTr —
# the separate imagesTs folder contains unlabelled hospital data outside our split.
CROPPED_IMG_TS = CROPPED_DIR / "imagesTr"  # test cases live in imagesTr

SPLIT_FILE = PROJECT_ROOT / "data" / "metadata" / "splits" / "train_test_split.json"

NNUNET_BASE    = PROJECT_ROOT / "experiments" / "nnunet"
DATASET_NAME   = "Dataset002_PancreasMultilabelCropped"
NNUNET_RAW     = NNUNET_BASE / "nnUNet_raw"     / DATASET_NAME
NNUNET_PREPROC = NNUNET_BASE / "nnUNet_preprocessed" / DATASET_NAME

# ─── Label mapping ─────────────────────────────────────────────────────────────
LABELS = {
    "background": 0,
    "pancreas":   1,
    "tumor":      2,
    "veins":      3,
    "arteries":   4,
}


# ─── Helpers ───────────────────────────────────────────────────────────────────
def normalize_case_id(raw_id: str) -> str:
    """
    Converts the short IDs stored in the JSON splits to zero-padded filenames.
    e.g. 'rtum9'  → 'rtum009'
         'rtum35' → 'rtum035'
    """
    prefix = "rtum"
    number = int(raw_id[len(prefix):])
    return f"{prefix}{number:03d}"


def make_symlink(src: Path, dst: Path) -> None:
    """Creates an absolute symlink at *dst* pointing to *src*. Overwrites if exists."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


# ─── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    # Sanity check: cropped data must already exist
    if not CROPPED_IMG_TR.exists():
        raise FileNotFoundError(
            f"Cropped imagesTr not found at {CROPPED_IMG_TR}.\n"
            "Run 'python scripts/crop_dataset.py' first."
        )

    # Load project splits
    with open(SPLIT_FILE) as f:
        project_splits = json.load(f)

    train_ids     = [normalize_case_id(c) for c in project_splits["train"]]
    val_ids       = [normalize_case_id(c) for c in project_splits["val"]]
    test_ids      = [normalize_case_id(c) for c in project_splits["test"]]
    train_val_ids = train_ids + val_ids

    print("Split summary:")
    print(f"  nnUNet imagesTr (train+val) : {len(train_val_ids)} cases")
    print(f"  nnUNet imagesTs (test)      : {len(test_ids)} cases")
    print(f"  Fold-0 train/val breakdown  : {len(train_ids)} / {len(val_ids)}")
    print()

    # ── Create directory structure ────────────────────────────────────────────
    images_tr_dir = NNUNET_RAW / "imagesTr"
    labels_tr_dir = NNUNET_RAW / "labelsTr"
    images_ts_dir = NNUNET_RAW / "imagesTs"

    for directory in (images_tr_dir, labels_tr_dir, images_ts_dir, NNUNET_PREPROC):
        directory.mkdir(parents=True, exist_ok=True)

    # ── Symlink training cases ────────────────────────────────────────────────
    print("Symlinking imagesTr + labelsTr ...")
    for case_id in train_val_ids:
        # Note: cropped imagesTr files do NOT have the _0000 suffix yet —
        # nnUNet naming convention adds _0000 for the single CT modality.
        src_img   = CROPPED_IMG_TR / f"{case_id}.nii.gz"
        src_label = CROPPED_LBL_TR / f"{case_id}.nii.gz"

        if not src_img.exists():
            raise FileNotFoundError(f"Missing cropped image: {src_img}")
        if not src_label.exists():
            raise FileNotFoundError(f"Missing cropped label: {src_label}")

        make_symlink(src_img,   images_tr_dir / f"{case_id}_0000.nii.gz")
        make_symlink(src_label, labels_tr_dir / f"{case_id}.nii.gz")

    # ── Symlink test cases (images only) ─────────────────────────────────────
    # Test cases in our split are labelled scans that live in imagesTr.
    print("Symlinking imagesTs ...")
    for case_id in test_ids:
        src_img = CROPPED_IMG_TR / f"{case_id}.nii.gz"   # always in imagesTr
        if not src_img.exists():
            raise FileNotFoundError(f"Missing cropped test image: {src_img}")
        make_symlink(src_img, images_ts_dir / f"{case_id}_0000.nii.gz")

    # ── Write dataset.json ────────────────────────────────────────────────────
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels":        LABELS,
        "numTraining":   len(train_val_ids),
        "file_ending":   ".nii.gz",
        "name":          DATASET_NAME,
        "description": (
            "Multi-label 3D pancreatic CT segmentation (private UGR/hospital dataset). "
            "5 classes: background, pancreas, tumor, veins, arteries. "
            "Pre-cropped to body bounding box via scripts/crop_dataset.py."
        ),
        "reference": "TFG — Marco Girela Vida, Universidad de Granada",
        "licence":   "Private — not publicly distributable",
        "release":   "2.0",
    }
    dataset_json_path = NNUNET_RAW / "dataset.json"
    with open(dataset_json_path, "w") as f:
        json.dump(dataset_json, f, indent=4)
    print(f"dataset.json written → {dataset_json_path}")

    # ── Write splits_final.json ───────────────────────────────────────────────
    splits_final = [
        {"train": train_ids, "val": val_ids}
    ]
    splits_path = NNUNET_PREPROC / "splits_final.json"
    with open(splits_path, "w") as f:
        json.dump(splits_final, f, indent=4)
    print(f"splits_final.json written → {splits_path}")
    print("  Fold 0 configured to match our project's train/val split.")

    # ── Final summary ─────────────────────────────────────────────────────────
    n_images_tr = len(list(images_tr_dir.glob("*.nii.gz")))
    n_labels_tr = len(list(labels_tr_dir.glob("*.nii.gz")))
    n_images_ts = len(list(images_ts_dir.glob("*.nii.gz")))

    print()
    print("─" * 60)
    print(f"✓  Dataset002 layout created at: {NNUNET_RAW}")
    print(f"   imagesTr : {n_images_tr} symlinks")
    print(f"   labelsTr : {n_labels_tr} symlinks")
    print(f"   imagesTs : {n_images_ts} symlinks")
    print()
    print("Next steps:")
    print("  1. sbatch scripts/slurm/nnunet_preprocess_cropped.sh")
    print("  2. sbatch scripts/slurm/nnunet_train_lowres.sh        (after step 1)")
    print("  3. sbatch scripts/slurm/nnunet_train_cascade.sh       (after step 2)")
    print("  4. sbatch scripts/slurm/nnunet_predict_cascade.sh     (after step 3)")


if __name__ == "__main__":
    main()
