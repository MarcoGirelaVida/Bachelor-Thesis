#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# One-off diagnostic: run the DS003 (label-cropped) DA5Segord0 model on the
# label-cropped TEST set, to test whether the train/test FOV mismatch explains
# DS003's poor veins/arteries scores.
#
# Submit with:
#   sbatch --nodelist=<gpu_node> scripts/slurm/infer_labelcrop_test.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=ds003_lcrop
#SBATCH --output=experiments/nnunet/logs/infer_labelcrop_%j.out
#SBATCH --error=experiments/nnunet/logs/infer_labelcrop_%j.err
#SBATCH --partition=dios
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
PIXI="${PROJECT_ROOT}/bin/pixi"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

IN_DIR="${PROJECT_ROOT}/experiments/nnunet/labelcrop_test/images"
OUT_DIR="${PROJECT_ROOT}/experiments/nnunet/labelcrop_test/predictions"
mkdir -p "${OUT_DIR}" "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "============================================================"
echo " DS003 label-cropped TEST inference"
echo " Input : ${IN_DIR}"
echo " Output: ${OUT_DIR}"
echo " Node  : $(hostname)   Job: ${SLURM_JOB_ID:-local}   $(date)"
echo "============================================================"

${PIXI} run nnUNetv2_predict \
    -i  "${IN_DIR}" \
    -o  "${OUT_DIR}" \
    -d  3 \
    -c  3d_fullres \
    -tr nnUNetTrainer1e3_250e_DA5Segord0 \
    -p  nnUNetResEncUNetLPlans \
    -f  0 \
    -chk checkpoint_best.pth \
    --save_probabilities

echo "Inference complete: $(date)"
