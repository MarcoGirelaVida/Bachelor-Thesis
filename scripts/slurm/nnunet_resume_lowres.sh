#!/bin/bash
#SBATCH --job-name=nnunet_res_low
#SBATCH --output=experiments/nnunet/logs/resume_lowres_%j.out
#SBATCH --error=experiments/nnunet/logs/resume_lowres_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera
# Resume Stage 1 (3d_lowres) after HPC time-limit kill.
# checkpoint_latest.pth must exist in the nnUNet results folder.

set -euo pipefail

PIXI="/home/mgirela/.pixi/bin/pixi"
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

echo "Project root: ${PROJECT_ROOT}"
echo "Job started:  $(date)"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export NNUNET_TRAIN_CMD="${PROJECT_ROOT}/.pixi/envs/nnunet/bin/nnUNetv2_train"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

${PIXI} run -e nnunet python -c \
    "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"

echo "Resuming Stage 1 (3d_lowres) ..."
${PIXI} run -e default python scripts/nnunet_mlflow_wrapper.py \
    --dataset 2 \
    --config  3d_lowres \
    --fold    0 \
    --trainer nnUNetTrainerDiceFocal \
    --experiment-name "nnunet_v2_cropped_cascade" \
    --run-name "cascade_dicefocal_lowres_fold0" \
    --npz \
    --continue \
    --notify

echo ""
echo "✓ Stage 1 resumed/completed: $(date)"
