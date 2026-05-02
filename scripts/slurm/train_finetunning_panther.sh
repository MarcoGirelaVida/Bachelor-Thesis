#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Fine-tuning nnUNet v2 in PANTHER: using PANTHER nnUNet
#
# Usage: sbatch scripts/slurm/train_finetunning_panther.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_finetuning_panther
#SBATCH --output=experiments/nnunet/logs/train_finetuning_panther_%A_%a.out
#SBATCH --error=experiments/nnunet/logs/train_finetuning_panther_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera,dionisio
#SBATCH --array=0-2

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
FOLD=${SLURM_ARRAY_TASK_ID}
TRAINER="nnUNetTrainer1e3"
PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"

# ── MLflow tracking ─────────────────────────────────────────────────────────
# All vars are optional — sensible defaults are used when unset.
export MLFLOW_TRACKING_URI="file://${PROJECT_ROOT}/experiments/mlruns"
export MLFLOW_EXPERIMENT="${DATASET_NAME}"
export MLFLOW_RUN_NAME="${TRAINER}__${PLANS}__fold${FOLD}"
export MLFLOW_PRETRAINED_WEIGHTS="${PRETRAINED_WEIGHTS}"
# Extra free-form tags as a JSON dict (optional):
export MLFLOW_TAGS='{"node": "hera", "phase": "finetuning"}'
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "Training     : Dataset ${DATASET_ID} | ${CONFIG} | ${PLANS} | fold ${FOLD}"

${PIXI} run nnUNetv2_train "${DATASET_ID}" "${CONFIG}" "${FOLD}" \
    -p "${PLANS}" \
    -tr "${TRAINER}" \
    -pretrained_weights "${PRETRAINED_WEIGHTS}" \
    --npz

echo ""
echo "✓ Fullres training complete: $(date)"
echo "  Next: sbatch scripts/slurm/predict.sh"
