#!/bin/bash
#SBATCH --job-name=nnunet_lowres
#SBATCH --output=experiments/nnunet/logs/train_lowres_%j.out
#SBATCH --error=experiments/nnunet/logs/train_lowres_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=dionisio
# Stage 1 of the cascade: trains 3d_lowres on Dataset002 (cropped).
# Output soft predictions (--npz) are needed by Stage 2 (3d_cascade_fullres).
# Titan RTX (24 GB) — 3d_lowres is small and fits comfortably.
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

# Project root on PYTHONPATH so src.nnunet_extensions is importable in both envs
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# Direct the wrapper to the nnunet env's nnUNetv2_train binary
export NNUNET_TRAIN_CMD="${PROJECT_ROOT}/.pixi/envs/nnunet/bin/nnUNetv2_train"

# Ensure custom trainers are registered in the nnunet environment
python scripts/nnunet_register_trainers.py

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

# ─── GPU sanity check ─────────────────────────────────────────────────────────
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"
${PIXI} run -e nnunet python -c \
    "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"
echo ""

# ─── Stage 1 — 3d_lowres ─────────────────────────────────────────────────────
# Wrapper runs in 'default' env (has mlflow/requests/src.*).
# It spawns nnUNetv2_train from the nnunet env via NNUNET_TRAIN_CMD.
echo "Launching Stage 1 (3d_lowres) via MLflow wrapper ..."
${PIXI} run -e default python scripts/nnunet_mlflow_wrapper.py \
    --dataset 2 \
    --config  3d_lowres \
    --fold    0 \
    --trainer nnUNetTrainerDiceFocal \
    --experiment-name "nnunet_v2_cropped_cascade" \
    --run-name "cascade_dicefocal_lowres_fold0" \
    --npz \
    --num-gpus 2 \
    --notify

echo ""
echo "✓ Stage 1 complete: $(date)"
echo ""
echo "Next: sbatch scripts/slurm/nnunet_train_cascade.sh"
