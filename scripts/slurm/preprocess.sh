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
#SBATCH --nodelist=dionisio

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
# Auto-detect GPU memory to optimize patch size planning
if command -v nvidia-smi &> /dev/null; then
    _mem_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
    _mem_gb=$((_mem_mib / 1024))
    # Leave an 8GB overhead for safety if >= 24GB, else 4GB
    if [ "$_mem_gb" -ge 24 ]; then
        GPU_MEM_GB=$((_mem_gb - 8))
    else
        GPU_MEM_GB=$((_mem_gb - 4))
    fi
else
    GPU_MEM_GB=24
fi
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"
echo "VRAM Target  : ${GPU_MEM_GB} GB (Auto-detected)"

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
