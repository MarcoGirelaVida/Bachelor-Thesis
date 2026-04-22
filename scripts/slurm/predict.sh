#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Run inference on the test set using a trained nnUNet model.
#
# For cascade models: set CONFIG=3d_cascade_fullres.
# For single-stage:   set CONFIG=3d_fullres.
#
# Usage: sbatch scripts/slurm/predict.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_predict
#SBATCH --output=experiments/nnunet/logs/predict_%j.out
#SBATCH --error=experiments/nnunet/logs/predict_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera

set -euo pipefail

PIXI="/home/mgirela/.pixi/bin/pixi"
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
CONFIG="3d_cascade_fullres"
FOLD=0
TRAINER="nnUNetTrainerDiceFocal"
OUTPUT_TAG="${TRAINER}_${CONFIG}_fold${FOLD}"
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "Predicting   : Dataset ${DATASET_ID} | ${CONFIG} | fold ${FOLD} | ${TRAINER}"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

INPUT_DIR="${nnUNet_raw}/${DATASET_NAME}/imagesTs"
OUTPUT_DIR="${PROJECT_ROOT}/experiments/nnunet/predictions/${OUTPUT_TAG}"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

${PIXI} run python scripts/register_trainers.py
${PIXI} run python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"

echo "Input  : ${INPUT_DIR}"
echo "Output : ${OUTPUT_DIR}"
echo ""

${PIXI} run nnUNetv2_predict \
    -i  "${INPUT_DIR}" \
    -o  "${OUTPUT_DIR}" \
    -d  "${DATASET_ID}" \
    -c  "${CONFIG}" \
    -tr "${TRAINER}" \
    -f  "${FOLD}" \
    --save_probabilities

echo ""
echo "✓ Prediction complete: $(date)"
echo "  Segmentations in: ${OUTPUT_DIR}"
echo ""
echo "Next: sbatch scripts/slurm/evaluate.sh"
