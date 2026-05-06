#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# fix_dataset002.sh
#
# Adds the 14 missing cases to Dataset002_PancreasMultilabelCropped so that
# all 88 cases from kfold_cv.json are available for training.
#
# Background:
#   data/cropped/ has all 88 cropped cases, but Dataset002 in nnUNet_raw only
#   has 74. The 14 missing cases were originally used as a held-out test set
#   in the Dataset001 setup, but the current kfold_cv.json uses all 88 as the
#   training pool (fold 0: 66 train, 22 val).
#
# What this script does:
#   1. Copies the 14 missing images from data/cropped/imagesTr/ →
#      experiments/nnunet/nnUNet_raw/Dataset002.../imagesTr/  (adds _0000 suffix)
#   2. Copies the 14 missing labels from data/cropped/labelsTr/ →
#      experiments/nnunet/nnUNet_raw/Dataset002.../labelsTr/
#   3. Updates dataset.json: numTraining 74 → 88
#
# After running this script you MUST re-run preprocessing:
#   sbatch scripts/slurm/preprocess.sh
#   (or just: bin/pixi run nnUNetv2_preprocess -d 2 -c 3d_fullres -p nnUNetPlans -np 8)
#
# Usage:
#   bash scripts/fix_dataset002.sh [--dry-run]
# ──────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "[DRY RUN] No files will be modified."
fi

CROPPED_IMAGES="${PROJECT_ROOT}/data/cropped/imagesTr"
CROPPED_LABELS="${PROJECT_ROOT}/data/cropped/labelsTr"
DATASET_RAW="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw/Dataset002_PancreasMultilabelCropped"
DS_IMAGES="${DATASET_RAW}/imagesTr"
DS_LABELS="${DATASET_RAW}/labelsTr"
DS_JSON="${DATASET_RAW}/dataset.json"

# The 14 cases currently missing from Dataset002
MISSING_CASES=(
    rtum001 rtum003 rtum013 rtum019 rtum020 rtum026 rtum033
    rtum058 rtum069 rtum070 rtum071 rtum079 rtum082 rtum087
)

echo "Project root : ${PROJECT_ROOT}"
echo "Cases to add : ${#MISSING_CASES[@]}"
echo ""

# ── Validate source files exist ───────────────────────────────────────────────
echo "Checking source files..."
ERRORS=0
for case_id in "${MISSING_CASES[@]}"; do
    img="${CROPPED_IMAGES}/${case_id}.nii.gz"
    lbl="${CROPPED_LABELS}/${case_id}.nii.gz"
    if [[ ! -f "${img}" ]]; then
        echo "  [ERROR] Missing image: ${img}"
        ((ERRORS++)) || true
    fi
    if [[ ! -f "${lbl}" ]]; then
        echo "  [ERROR] Missing label: ${lbl}"
        ((ERRORS++)) || true
    fi
done
if [[ ${ERRORS} -gt 0 ]]; then
    echo ""
    echo "[ERROR] ${ERRORS} source file(s) not found. Aborting."
    exit 1
fi
echo "  All 14 source files found."

# ── Copy missing images and labels ───────────────────────────────────────────
echo ""
echo "Copying files to Dataset002..."
for case_id in "${MISSING_CASES[@]}"; do
    src_img="${CROPPED_IMAGES}/${case_id}.nii.gz"
    dst_img="${DS_IMAGES}/${case_id}_0000.nii.gz"
    src_lbl="${CROPPED_LABELS}/${case_id}.nii.gz"
    dst_lbl="${DS_LABELS}/${case_id}.nii.gz"

    if [[ "${DRY_RUN}" == true ]]; then
        echo "  [dry] cp ${src_img} → ${dst_img}"
        echo "  [dry] cp ${src_lbl} → ${dst_lbl}"
    else
        cp "${src_img}" "${dst_img}"
        cp "${src_lbl}" "${dst_lbl}"
        echo "  OK ${case_id}"
    fi
done

# ── Update dataset.json: numTraining 74 → 88 ─────────────────────────────────
echo ""
echo "Updating dataset.json (numTraining: 74 → 88)..."
if [[ "${DRY_RUN}" == true ]]; then
    echo "  [dry] Would update numTraining to 88 in ${DS_JSON}"
else
    # Use Python for safe JSON editing
    python3 - <<EOF
import json
from pathlib import Path

p = Path("${DS_JSON}")
with open(p) as f:
    d = json.load(f)

old_n = d.get("numTraining")
d["numTraining"] = 88

with open(p, "w") as f:
    json.dump(d, f, indent=4)

print(f"  Updated numTraining: {old_n} → 88")
EOF
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
if [[ "${DRY_RUN}" == true ]]; then
    echo "[DRY RUN] No files were modified."
    echo "Run without --dry-run to apply the changes."
else
    echo "============================================================"
    echo " Dataset002 updated: now has 88 cases."
    echo ""
    echo " NEXT STEP — re-run preprocessing to generate the missing"
    echo " preprocessed files for the 14 new cases:"
    echo ""
    echo "   bin/pixi run nnUNetv2_preprocess \\"
    echo "       -d 2 -c 3d_fullres -p nnUNetPlans -np 8"
    echo ""
    echo " Or to preprocess all configurations at once:"
    echo "   sbatch scripts/slurm/preprocess.sh"
    echo "============================================================"
fi
