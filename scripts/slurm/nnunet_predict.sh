#!/bin/bash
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

# Use absolute path for pixi to bypass PATH issues on compute nodes
PIXI="/home/mgirela/.pixi/bin/pixi"

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
echo "Project root (from SLURM_SUBMIT_DIR): ${PROJECT_ROOT}"
echo "Job started:  $(date)"

# ─── nnUNet environment variables ─────────────────────────────────────────────
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

# Input and output directories
INPUT_DIR="${nnUNet_raw}/Dataset001_PancreasMultilabel/imagesTs"
OUTPUT_DIR="${PROJECT_ROOT}/experiments/nnunet/predictions/fold_0"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "Input  (test images): ${INPUT_DIR}"
echo "Output (predictions): ${OUTPUT_DIR}"
echo ""

# ─── Predict ──────────────────────────────────────────────────────────────────
# -i   : input folder (imagesTs — our 14 test cases)
# -o   : output folder
# -d 1 : Dataset001
# -c 3d_fullres : configuration used during training
# -f 0 : fold 0 checkpoint
# --save_probabilities : save soft predictions (useful for analysis)
echo "Running nnUNetv2_predict ..."
${PIXI} run -e nnunet nnUNetv2_predict \
    -i  "${INPUT_DIR}" \
    -o  "${OUTPUT_DIR}" \
    -d  1 \
    -c  3d_fullres \
    -f  0 \
    --save_probabilities

echo ""
echo "✓ Prediction complete: $(date)"
echo "  Segmentations in: ${OUTPUT_DIR}"
echo ""
echo "Run evaluation:"
echo "  sbatch scripts/slurm/nnunet_evaluate.sh"
