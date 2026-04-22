#!/bin/bash
#SBATCH --job-name=nnunet_preproc2
#SBATCH --output=experiments/nnunet/logs/preprocess_cropped_%j.out
#SBATCH --error=experiments/nnunet/logs/preprocess_cropped_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera
# NOTE: preprocessing is CPU-only — no GPU requested
# Dataset002 (cropped) needs BOTH 3d_lowres AND 3d_cascade_fullres configs preprocessed.

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

echo "Project root: ${PROJECT_ROOT}"
echo "Job started:  $(date)"

# ─── nnUNet environment variables ─────────────────────────────────────────────
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "nnUNet_raw:          ${nnUNet_raw}"
echo "nnUNet_preprocessed: ${nnUNet_preprocessed}"
echo ""

# ─── Sanity check ─────────────────────────────────────────────────────────────
DATASET_JSON="${nnUNet_raw}/Dataset002_PancreasMultilabelCropped/dataset.json"
if [ ! -f "${DATASET_JSON}" ]; then
    echo "ERROR: dataset.json not found at ${DATASET_JSON}"
    echo "Run first: pixi run python scripts/nnunet_prepare_dataset_cropped.py"
    exit 1
fi

# ─── Plan + Preprocess ────────────────────────────────────────────────────────
# -d 2                          : Dataset002_PancreasMultilabelCropped
# -c 3d_lowres 3d_cascade_fullres : BOTH stages must be preprocessed for the cascade
# -np 8                         : 8 parallel processes
# --verify_dataset_integrity    : safety check before heavy processing
echo "Running nnUNetv2_plan_and_preprocess for Dataset002 (Targeting 40GB VRAM) ..."
${PIXI} run -e nnunet nnUNetv2_plan_and_preprocess \
    -d 2 \
    -c 3d_lowres 3d_cascade_fullres \
    -gpu_memory_target 40 \
    -np 8 \
    --verify_dataset_integrity

echo ""
echo "✓ Preprocessing complete: $(date)"
echo "  Results in: ${nnUNet_preprocessed}/Dataset002_PancreasMultilabelCropped/"
echo ""
echo "Next: sbatch scripts/slurm/nnunet_train_lowres.sh"
