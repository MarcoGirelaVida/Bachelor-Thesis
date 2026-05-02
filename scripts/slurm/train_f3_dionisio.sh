#!/bin/bash
#SBATCH --job-name=nnunet_f3_dionisio
#SBATCH --output=experiments/nnunet/logs/train_f3_dionisio_%j.out
#SBATCH --error=experiments/nnunet/logs/train_f3_dionisio_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=dionisio

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"
export nnUNet_compile="F"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

DATASET_ID=002
CONFIG="3d_fullres"
PLANS="nnUNetResEncUNetLPlans"
FOLD=3
TRAINER="nnUNetTrainer1e3"
PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "Training     : Dataset ${DATASET_ID} | ${CONFIG} | ${PLANS} | fold ${FOLD} on dionisio"

${PIXI} run nnUNetv2_train "${DATASET_ID}" "${CONFIG}" "${FOLD}" \
    -p "${PLANS}" \
    -tr "${TRAINER}" \
    -pretrained_weights "${PRETRAINED_WEIGHTS}" \
    --npz
