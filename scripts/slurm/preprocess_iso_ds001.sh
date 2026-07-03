#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# One-off CPU preprocessing for the isotropic 1x1x1 classic baseline.
# Resamples Dataset001 to 1x1x1 under the nnUNetPlans_24G_iso plans (already
# generated via nnUNetv2_plan_experiment). 3d_fullres only.
#
# Usage: sbatch scripts/slurm/preprocess_iso_ds001.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_preproc_iso
#SBATCH --output=experiments/nnunet/logs/preprocess_iso_%j.out
#SBATCH --error=experiments/nnunet/logs/preprocess_iso_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=dionisio

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

echo "Job started : $(date) on $(hostname)"
echo "Resampling Dataset001 to 1x1x1 (plans nnUNetPlans_24G_iso, 3d_fullres)"

${PIXI} run nnUNetv2_preprocess \
    -d 1 \
    -plans_name nnUNetPlans_24G_iso \
    -c 3d_fullres \
    -np 8

echo "✓ Iso preprocessing complete: $(date)"
