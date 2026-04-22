#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# nnUNet plan + preprocess for the cropped dataset (Dataset002).
# Preprocesses both 3d_lowres and 3d_cascade_fullres configs in one job.
# CPU-only — no GPU requested.
#
# Usage: sbatch scripts/slurm/preprocess.sh
# Run this BEFORE any training job.
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_preproc
#SBATCH --output=experiments/nnunet/logs/preprocess_%j.out
#SBATCH --error=experiments/nnunet/logs/preprocess_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera

set -euo pipefail

PIXI="/home/mgirela/.pixi/bin/pixi"
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
# GPU memory target in GB — controls patch size planning (our Titan RTX has 24 GB)
GPU_MEM_GB=24
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

# Sanity check: dataset must have been prepared first
DATASET_JSON="${nnUNet_raw}/${DATASET_NAME}/dataset.json"
if [ ! -f "${DATASET_JSON}" ]; then
    echo "ERROR: dataset.json not found at ${DATASET_JSON}"
    echo "Run first: pixi run python scripts/prepare_dataset.py"
    exit 1
fi

# Plan + preprocess both cascade configs in one shot
echo "Running nnUNetv2_plan_and_preprocess ..."
${PIXI} run nnUNetv2_plan_and_preprocess \
    -d "${DATASET_ID}" \
    -c 3d_lowres 3d_cascade_fullres \
    -gpu_memory_target "${GPU_MEM_GB}" \
    -np 8 \
    --verify_dataset_integrity

echo ""
echo "✓ Preprocessing complete: $(date)"
echo "  Results in: ${nnUNet_preprocessed}/${DATASET_NAME}/"
echo ""
echo "Next: sbatch scripts/slurm/train_lowres.sh"
