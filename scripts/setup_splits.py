"""
setup_splits.py
===============
Convert data/metadata/splits/kfold_cv.json into nnU-Net's splits_final.json
format and write it to the preprocessed dataset directory.

Run this before training to ensure nnU-Net uses your stratified cross-validation
splits instead of its auto-generated ones.

Usage:
    python scripts/setup_splits.py \\
        --fold 0 \\
        --dataset_preprocessed_dir experiments/nnunet/nnUNet_preprocessed/Dataset002_PancreasMultilabelCropped

The script will raise a descriptive error if any case IDs from kfold_cv.json
are missing from Dataset002/imagesTr (e.g. because the dataset was not updated
with the full 88 cases yet).
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KFOLD_JSON = PROJECT_ROOT / "experiments" / "nnunet" / "nnUNet_raw" / "metadata" / "splits" / "kfold_cv.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write splits_final.json from kfold_cv.json for nnU-Net training."
    )
    parser.add_argument(
        "--fold", type=int, required=True,
        help="Fold index from kfold_cv.json to use (e.g. 0)."
    )
    parser.add_argument(
        "--dataset_preprocessed_dir", required=True,
        help="Path to the nnUNet preprocessed dataset directory "
             "(e.g. experiments/nnunet/nnUNet_preprocessed/Dataset002_PancreasMultilabelCropped)."
    )
    args = parser.parse_args()

    preprocessed_dir = Path(args.dataset_preprocessed_dir).resolve()
    if not preprocessed_dir.exists():
        print(f"[ERROR] Preprocessed directory not found: {preprocessed_dir}", file=sys.stderr)
        print("  Run preprocessing first: sbatch scripts/slurm/preprocess.sh", file=sys.stderr)
        sys.exit(1)

    # ── Load kfold_cv.json ────────────────────────────────────────────────────
    if not KFOLD_JSON.exists():
        print(f"[ERROR] kfold_cv.json not found: {KFOLD_JSON}", file=sys.stderr)
        sys.exit(1)

    with open(KFOLD_JSON) as f:
        kfold = json.load(f)

    fold_str = str(args.fold)
    if fold_str not in kfold:
        available = sorted(kfold.keys(), key=int)
        print(f"[ERROR] Fold {args.fold} not found in kfold_cv.json.", file=sys.stderr)
        print(f"  Available folds: {available}", file=sys.stderr)
        sys.exit(1)

    train_cases: list = kfold[fold_str]["train"]
    val_cases:   list = kfold[fold_str]["val"]
    all_cases = set(train_cases) | set(val_cases)

    print(f"[INFO] kfold_cv.json fold {args.fold}: "
          f"train={len(train_cases)} cases, val={len(val_cases)} cases")

    # ── Verify all cases exist in nnUNet_raw imagesTr ─────────────────────────
    # The preprocessed dir lives at:
    #   <nnUNet_preprocessed>/<DatasetXXX_Name>/
    # The raw dir lives at:
    #   <nnUNet_raw>/<DatasetXXX_Name>/imagesTr/
    raw_images_dir = preprocessed_dir.parent.parent / "nnUNet_raw" / preprocessed_dir.name / "imagesTr"

    if raw_images_dir.exists():
        available_cases = {
            f.name.replace("_0000.nii.gz", "")
            for f in raw_images_dir.glob("*_0000.nii.gz")
        }
        missing = sorted(all_cases - available_cases)
        if missing:
            print(
                f"\n[ERROR] {len(missing)} case(s) from kfold_cv.json fold {args.fold} "
                f"are missing from Dataset imagesTr.",
                file=sys.stderr,
            )
            print(
                f"  Expected location: {raw_images_dir}",
                file=sys.stderr,
            )
            print(f"  Missing cases:", file=sys.stderr)
            for c in missing:
                print(f"    - {c}", file=sys.stderr)
            print(
                "\n  Fix: add the missing cases to Dataset002/imagesTr and Dataset002/labelsTr,\n"
                "  then re-run preprocessing:\n"
                "    sbatch scripts/slurm/preprocess.sh",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"[INFO] All {len(all_cases)} cases verified in {raw_images_dir.name}/")
    else:
        print(
            f"[WARNING] Could not verify cases — raw imagesTr not found at:\n"
            f"  {raw_images_dir}\n"
            f"  Proceeding anyway; nnUNetv2_train will fail if cases are missing."
        )

    # ── Write splits_final.json ───────────────────────────────────────────────
    # nnU-Net expects a list of dicts, one per fold, and selects fold N as
    # splits_final[N]. We therefore write ALL folds from kfold_cv.json in numeric order so that `nnUNetv2_train -f N` picks the correct stratified fold for ANY
    # N — not just 0.
    #
    # NOTE: the previous version wrote a single-fold list (only the requested
    # fold, at index 0). That silently broke every FOLD != 0: nnU-Net could not
    # find splits_final[N], so it fell back to its own random (seeded) 80:20 split,
    # producing a *leaked, non-stratified* validation set. Several early runs
    # (e.g. finetune_panther_fold3) were trained that way — see
    # experiments/mlruns_archive/.
    all_folds = sorted(kfold.keys(), key=int)
    splits_out = [{"train": kfold[f]["train"], "val": kfold[f]["val"]} for f in all_folds]
    out_path = preprocessed_dir / "splits_final.json"

    with open(out_path, "w") as f:
        json.dump(splits_out, f, indent=2)

    print(f"[OK]   splits_final.json written ({len(splits_out)} folds) → {out_path}")
    print(f"       requested fold {args.fold}: train={len(train_cases)}, val={len(val_cases)}")


if __name__ == "__main__":
    main()
