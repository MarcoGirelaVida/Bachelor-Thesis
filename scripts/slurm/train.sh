#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Train a single-stage nnUNet model (3d_fullres or 3d_lowres).
#
# Usage: sbatch scripts/slurm/train.sh
# Modify the variables in the USER CONFIG section before submitting.
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_train
#SBATCH --output=experiments/nnunet/logs/train_%j.out
#SBATCH --error=experiments/nnunet/logs/train_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera

set -euo pipefail

PIXI="/home/mgirela/.pixi/bin/pixi"
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainerDiceFocal"
EXPERIMENT_NAME="nnunet_pancreas"
RUN_NAME="${TRAINER}_${CONFIG}_fold${FOLD}"
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "Config       : Dataset ${DATASET_ID} | ${CONFIG} | fold ${FOLD} | ${TRAINER}"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

# ── Register custom trainers ──────────────────────────────────────────────────
${PIXI} run python scripts/register_trainers.py

# ── GPU sanity check ──────────────────────────────────────────────────────────
${PIXI} run python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"

# ── Train ─────────────────────────────────────────────────────────────────────
${PIXI} run python scripts/wrapper.py \
    --dataset        "${DATASET_ID}" \
    --dataset-name   "${DATASET_NAME}" \
    --config         "${CONFIG}" \
    --fold           "${FOLD}" \
    --trainer        "${TRAINER}" \
    --experiment-name "${EXPERIMENT_NAME}" \
    --run-name       "${RUN_NAME}" \
    --npz \
    --notify

echo ""
echo "✓ Training complete: $(date)"
