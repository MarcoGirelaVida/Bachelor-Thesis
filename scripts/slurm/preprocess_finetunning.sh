#!/bin/bash
#SBATCH --job-name=nnunet_preproc_finetunning
#SBATCH --output=experiments/nnunet/logs/preprocess_finetunning_%j.out
#SBATCH --error=experiments/nnunet/logs/preprocess_finetunning_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"
mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=002
GPU_MEM_GB=40
# Size of the residual encoder, either XL, L, M
PLANS=nnUNetPlannerResEncXL
CONFIG=3d_fullres

${PIXI} run nnUNetv2_extract_fingerprint -d ${DATASET_ID}

# We skip plan_experiment because we are using the exact plans from the pretrained model
# ${PIXI} run nnUNetv2_plan_experiment -d ${DATASET_ID} -pl ${PLANS} --gpu_memory_target ${GPU_MEM_GB} -overwrite_target_spacing 1 1 1

${PIXI} run nnUNetv2_preprocess -d ${DATASET_ID} -c ${CONFIG} -p nnUNetResEncUNetLPlansPancCTMultiTalentV2


