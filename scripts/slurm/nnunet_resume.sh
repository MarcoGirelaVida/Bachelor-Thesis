#!/bin/bash
#SBATCH --job-name=nnunet_resume
#SBATCH --output=experiments/nnunet/logs/resume_%j.out
#SBATCH --error=experiments/nnunet/logs/resume_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera
# Titan RTX has 24 GB VRAM — nnUNet 3d_fullres fits comfortably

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

# ─── GPU sanity check ─────────────────────────────────────────────────────────
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
${PIXI} run -e nnunet python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"
echo ""

# ─── Train ────────────────────────────────────────────────────────────────────
# --c           : CONTINUE from the latest checkpoint
echo "Resuming nnUNetv2_train ..."
${PIXI} run -e nnunet nnUNetv2_train \
    1 \
    3d_fullres \
    0 \
    --npz \
    --c

echo ""
echo "✓ Training complete: $(date)"
echo "  Checkpoints in: ${nnUNet_results}/Dataset001_PancreasMultilabel/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/"
echo ""
echo "Check validation Dice:"
echo "  cat ${nnUNet_results}/Dataset001_PancreasMultilabel/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/validation_raw/summary.json"
echo ""
echo "Submit the prediction job:"
echo "  sbatch scripts/slurm/nnunet_predict.sh"
