#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Fine-tuning nnUNet v2 with DA5 heavy augmentation (folds 0-2 job array)
#
# Trainer : nnUNetTrainer1e3_150e_DA5
#   order_data=3 (cubic), order_seg=1 (linear / soft-label edges)
#
# Usage: sbatch scripts/slurm/train_finetune_DA5.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=ft_DA5
#SBATCH --output=experiments/nnunet/logs/ft_DA5_%A.out
#SBATCH --error=experiments/nnunet/logs/ft_DA5_%A.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=dionisio

set -euo pipefail

export nnUNet_compile=F

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=002
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
CONFIG="3d_fullres"
PLANS="nnUNetResEncUNetLPlans"
FOLD=0
TRAINER="nnUNetTrainer1e3_250e_DA5"
PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"

# ── MLflow tracking ─────────────────────────────────────────────────────────
export MLFLOW_TRACKING_URI="file://${PROJECT_ROOT}/experiments/mlruns"
export MLFLOW_EXPERIMENT="${DATASET_NAME}"
export MLFLOW_RUN_NAME="${TRAINER}__${PLANS}__fold${FOLD}"
export MLFLOW_PRETRAINED_WEIGHTS="${PRETRAINED_WEIGHTS}"
export MLFLOW_TAGS='{"node": "dionisio", "phase": "finetuning", "augmentation": "DA5"}'
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "Training     : Dataset ${DATASET_ID} | ${CONFIG} | ${PLANS} | Trainer ${TRAINER} | fold ${FOLD}"

${PIXI} run nnUNetv2_train "${DATASET_ID}" "${CONFIG}" "${FOLD}" \
    -p "${PLANS}" \
    -tr "${TRAINER}" \
    -pretrained_weights "${PRETRAINED_WEIGHTS}"

echo ""
echo "✓ Training complete (DA5): $(date)"
