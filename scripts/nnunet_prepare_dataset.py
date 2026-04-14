"""
scripts/nnunet_prepare_dataset.py
==================================
Converts the project's raw NIfTI files into nnUNetv2 Dataset format.

    Dataset001_PancreasMultilabel
    ├── imagesTr/     ← 74 cases (train + val from train_test_split.json)
    ├── labelsTr/     ← 74 cases
    ├── imagesTs/     ← 14 cases (test from train_test_split.json)
    └── dataset.json

Files are created as **symlinks** — no data is copied (data/raw/ is read-only).

A custom `splits_final.json` is also written to nnUNet_preprocessed/ so that
fold 0 exactly matches our project's train/val split, enabling a direct
apple-to-apple performance comparison.

Usage
-----
    pixi run python scripts/nnunet_prepare_dataset.py
"""

import json
from pathlib import Path

# ─── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_IMAGES_TR = PROJECT_ROOT / "data" / "raw" / "imagesTr"
RAW_LABELS_TR = PROJECT_ROOT / "data" / "raw" / "labelsTr"

SPLIT_FILE = PROJECT_ROOT / "data" / "metadata" / "splits" / "train_test_split.json"

NNUNET_BASE    = PROJECT_ROOT / "experiments" / "nnunet"
DATASET_NAME   = "Dataset001_PancreasMultilabel"
NNUNET_RAW     = NNUNET_BASE / "nnUNet_raw"     / DATASET_NAME
NNUNET_PREPROC = NNUNET_BASE / "nnUNet_preprocessed" / DATASET_NAME

# ─── Label mapping (project convention: consistent with all other configs) ─────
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
    # Load project splits
    with open(SPLIT_FILE) as f:
        project_splits = json.load(f)

    train_ids    = [normalize_case_id(c) for c in project_splits["train"]]
    val_ids      = [normalize_case_id(c) for c in project_splits["val"]]
    test_ids     = [normalize_case_id(c) for c in project_splits["test"]]
    train_val_ids = train_ids + val_ids

    print(f"Split summary:")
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
        src_img   = RAW_IMAGES_TR / f"{case_id}.nii.gz"
        src_label = RAW_LABELS_TR / f"{case_id}.nii.gz"

        if not src_img.exists():
            raise FileNotFoundError(f"Missing image: {src_img}")
        if not src_label.exists():
            raise FileNotFoundError(f"Missing label: {src_label}")

        # nnUNet naming: image needs modality suffix _0000 (single CT modality)
        make_symlink(src_img,   images_tr_dir / f"{case_id}_0000.nii.gz")
        make_symlink(src_label, labels_tr_dir / f"{case_id}.nii.gz")

    # ── Symlink test cases (images only — labels kept separate for evaluation) ─
    print("Symlinking imagesTs ...")
    for case_id in test_ids:
        src_img = RAW_IMAGES_TR / f"{case_id}.nii.gz"
        if not src_img.exists():
            raise FileNotFoundError(f"Missing image: {src_img}")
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
            "5 classes: background, pancreas, tumor, veins, arteries."
        ),
        "reference": "TFG — Marco Girela Vida, Universidad de Granada",
        "licence":   "Private — not publicly distributable",
        "release":   "1.0",
    }
    dataset_json_path = NNUNET_RAW / "dataset.json"
    with open(dataset_json_path, "w") as f:
        json.dump(dataset_json, f, indent=4)
    print(f"dataset.json written → {dataset_json_path}")

    # ── Write splits_final.json ───────────────────────────────────────────────
    # nnUNet reads this from nnUNet_preprocessed/<Dataset>/splits_final.json.
    # Format: list of folds. Fold 0 = our exact train/val partition.
    # Case IDs must match the identifier part before "_0000.nii.gz" in imagesTr.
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
    print(f"✓  Dataset layout created at: {NNUNET_RAW}")
    print(f"   imagesTr : {n_images_tr} symlinks")
    print(f"   labelsTr : {n_labels_tr} symlinks")
    print(f"   imagesTs : {n_images_ts} symlinks")
    print()
    print("Next steps:")
    print("  1.  pixi install                        # pull nnunetv2 if not done")
    print("  2.  sbatch scripts/slurm/nnunet_preprocess.sh")
    print("  3.  sbatch scripts/slurm/nnunet_train.sh   (after step 2 finishes)")
    print("  4.  sbatch scripts/slurm/nnunet_predict.sh (after step 3 finishes)")


if __name__ == "__main__":
    main()
