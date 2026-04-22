#!/bin/bash
#SBATCH --job-name=nnunet_cascade
#SBATCH --output=experiments/nnunet/logs/train_cascade_%j.out
#SBATCH --error=experiments/nnunet/logs/train_cascade_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera
# Stage 2 of the cascade: 3d_cascade_fullres on Dataset002 (cropped).
# PREREQUISITE: Stage 1 (3d_lowres) must be fully trained (checkpoint_final.pth).
# Titan RTX (24 GB) — cascade fullres fits within 24 GB.
#
# Two-env architecture:
#   MLflow wrapper → pixi -e default  (has mlflow, src.*, requests)
#   nnUNetv2_train → pixi -e nnunet   (isolated, via NNUNET_TRAIN_CMD)

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

echo "Project root: ${PROJECT_ROOT}"
echo "Job started:  $(date)"

# ─── nnUNet environment variables ─────────────────────────────────────────────
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export NNUNET_TRAIN_CMD="${PROJECT_ROOT}/.pixi/envs/nnunet/bin/nnUNetv2_train"

# Ensure custom trainers are registered in the nnunet environment
python scripts/nnunet_register_trainers.py

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

# ─── Sanity check: Stage 1 must be complete ───────────────────────────────────
STAGE1_CHECKPOINT="${nnUNet_results}/Dataset002_PancreasMultilabelCropped/nnUNetTrainerDiceFocal__nnUNetPlans__3d_lowres/fold_0/checkpoint_final.pth"
if [ ! -f "${STAGE1_CHECKPOINT}" ]; then
    echo "ERROR: Stage 1 checkpoint not found at:"
    echo "  ${STAGE1_CHECKPOINT}"
    echo "Run nnunet_train_lowres.sh to completion first."
    exit 1
fi
echo "Stage 1 checkpoint confirmed. Proceeding with Stage 2."

# ─── GPU sanity check ─────────────────────────────────────────────────────────
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
${PIXI} run -e nnunet python -c \
    "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"
echo ""

# ─── Stage 2 — 3d_cascade_fullres ────────────────────────────────────────────
echo "Launching Stage 2 (3d_cascade_fullres) via MLflow wrapper ..."
${PIXI} run -e default python scripts/nnunet_mlflow_wrapper.py \
    --dataset 2 \
    --config  3d_cascade_fullres \
    --fold    0 \
    --trainer nnUNetTrainerDiceFocal \
    --experiment-name "nnunet_v2_cropped_cascade" \
    --run-name "cascade_dicefocal_fullres_fold0" \
    --npz \
    --num-gpus 2 \
    --notify

echo ""
echo "✓ Stage 2 complete: $(date)"
echo ""
echo "Next: sbatch scripts/slurm/nnunet_predict_cascade.sh"
