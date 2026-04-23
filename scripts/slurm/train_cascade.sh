#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Cascade training — Stage 2: 3d_cascade_fullres
#
# Requires Stage 1 (train_lowres.sh) to have completed with --npz.
# Stage 2 reads the low-res soft predictions and trains at full resolution.
#
# Usage: sbatch scripts/slurm/train_cascade.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_cascade
#SBATCH --output=experiments/nnunet/logs/train_cascade_%j.out
#SBATCH --error=experiments/nnunet/logs/train_cascade_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=dionisio

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
CONFIG="3d_cascade_fullres"
FOLD=0
TRAINER="nnUNetTrainerDiceFocal"
EXPERIMENT_NAME="nnunet_v2_cropped_cascade"
RUN_NAME="${TRAINER}_cascade_fold${FOLD}"
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "Stage 2      : Dataset ${DATASET_ID} | ${CONFIG} | fold ${FOLD} | ${TRAINER}"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

${PIXI} run python scripts/register_trainers.py
${PIXI} run python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"

${PIXI} run python scripts/wrapper.py \
    --dataset        "${DATASET_ID}" \
    --dataset-name   "${DATASET_NAME}" \
    --config         "${CONFIG}" \
    --fold           "${FOLD}" \
    --trainer        "${TRAINER}" \
    --experiment-name "${EXPERIMENT_NAME}" \
    --run-name       "${RUN_NAME}" \
    --npz \
    --num-gpus       2 \
    --notify

echo ""
echo "✓ Stage 2 (cascade fullres) complete: $(date)"
echo "  Next: sbatch scripts/slurm/predict.sh"
