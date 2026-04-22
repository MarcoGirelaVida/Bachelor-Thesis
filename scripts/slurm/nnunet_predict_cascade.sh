#!/bin/bash
#SBATCH --job-name=nnunet_pred_cas
#SBATCH --output=experiments/nnunet/logs/predict_cascade_%j.out
#SBATCH --error=experiments/nnunet/logs/predict_cascade_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera
# Predict test set using the trained Dataset002 cascade model.
# Cascade inference uses BOTH stage-1 and stage-2 models via nnUNetv2_predict.
# The -prev_stage_predictions flag is handled automatically when using
# the cascade config.

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

echo "Project root: ${PROJECT_ROOT}"
echo "Job started:  $(date)"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# Ensure custom trainers are registered in the nnunet environment
python scripts/nnunet_register_trainers.py

INPUT_DIR="${nnUNet_raw}/Dataset002_PancreasMultilabelCropped/imagesTs"
OUTPUT_DIR="${PROJECT_ROOT}/experiments/nnunet/predictions/dataset002_cascade_fold0"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "Input  (test images): ${INPUT_DIR}"
echo "Output (predictions): ${OUTPUT_DIR}"
echo ""

# ─── GPU sanity check ─────────────────────────────────────────────────────────
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
${PIXI} run -e nnunet python -c \
    "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"
echo ""

# ─── Predict (cascade) ────────────────────────────────────────────────────────
# -d 2                      : Dataset002_PancreasMultilabelCropped
# -c 3d_cascade_fullres     : cascade config (Stage 2 — uses Stage 1 internally)
# -tr nnUNetTrainerDiceFocal: must match the trainer used during training
# -f 0                      : fold 0
# --save_probabilities      : soft predictions for analysis / future ensembling
echo "Running nnUNetv2_predict (cascade) ..."
${PIXI} run -e nnunet nnUNetv2_predict \
    -i  "${INPUT_DIR}" \
    -o  "${OUTPUT_DIR}" \
    -d  2 \
    -c  3d_cascade_fullres \
    -tr nnUNetTrainerDiceFocal \
    -f  0 \
    --save_probabilities

echo ""
echo "✓ Prediction complete: $(date)"
echo "  Segmentations in: ${OUTPUT_DIR}"
echo ""
echo "Next: sbatch scripts/slurm/nnunet_evaluate_cascade.sh"
