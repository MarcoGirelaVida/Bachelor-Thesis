#!/bin/bash
#SBATCH --job-name=nnunet_preprocess
#SBATCH --output=experiments/nnunet/logs/preprocess_%j.out
#SBATCH --error=experiments/nnunet/logs/preprocess_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera
# NOTE: preprocessing is CPU-only — no GPU requested

set -euo pipefail

# Use absolute path for pixi to bypass PATH issues on compute nodes
PIXI="/home/mgirela/.pixi/bin/pixi"

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
echo "Project root (from SLURM_SUBMIT_DIR): ${PROJECT_ROOT}"
echo "Job started:  $(date)"

# ─── nnUNet environment variables ─────────────────────────────────────────────
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "nnUNet_raw:          ${nnUNet_raw}"
echo "nnUNet_preprocessed: ${nnUNet_preprocessed}"
echo "nnUNet_results:      ${nnUNet_results}"
echo ""

# ─── Verify dataset was prepared ──────────────────────────────────────────────
if [ ! -f "${nnUNet_raw}/Dataset001_PancreasMultilabel/dataset.json" ]; then
    echo "ERROR: dataset.json not found. Run prepare_dataset first:"
    echo "  ${PIXI} run python scripts/nnunet_prepare_dataset.py"
    exit 1
fi

# ─── Plan + Preprocess ────────────────────────────────────────────────────────
# -d 1               : Dataset001
# -c 3d_fullres      : only plan for the 3d_fullres configuration (skip 2D/lowres)
# -np 8              : use 8 parallel processes for preprocessing
# --verify_dataset_integrity : check all files before starting
echo "Running nnUNetv2_plan_and_preprocess ..."
${PIXI} run -e nnunet nnUNetv2_plan_and_preprocess \
    -d 1 \
    -c 3d_fullres \
    -np 8 \
    --verify_dataset_integrity

echo ""
echo "✓ Preprocessing complete: $(date)"
echo "  Results in: ${nnUNet_preprocessed}"
echo ""
echo "Submit the training job:"
echo "  sbatch scripts/slurm/nnunet_train.sh"
