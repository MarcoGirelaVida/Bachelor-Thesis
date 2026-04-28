#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Full Resolution Training: 3d_fullres
#
# Independent training at full resolution. Thanks to the 40GB VRAM target,
# the patch size is large enough that a cascade is likely unnecessary.
#
# Usage: sbatch scripts/slurm/train_fullres.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_fullres
#SBATCH --output=experiments/nnunet/logs/train_fullres_%j.out
#SBATCH --error=experiments/nnunet/logs/train_fullres_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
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
CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainerDiceFocal"
EXPERIMENT_NAME="nnunet_v2_cropped_fullres"
RUN_NAME="${TRAINER}_fullres_fold${FOLD}"
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "Training     : Dataset ${DATASET_ID} | ${CONFIG} | fold ${FOLD} | ${TRAINER}"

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
    --notify \
    --continue

echo ""
echo "✓ Fullres training complete: $(date)"
echo "  Next: sbatch scripts/slurm/predict.sh"
