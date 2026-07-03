#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# One-off CPU preprocessing for the genuine MEDIAN-spacing baselines.
# Resamples Dataset001 to the nnU-Net median target spacing [1.018, 0.806, 0.806]
# under the nnUNetPlans_24G plans. Its data_identifier is set to
# "nnUNetPlans_3d_fullres_median" (a NEW folder) so the existing isotropic
# nnUNetPlans_3d_fullres data is left untouched. The ResEnc-L median plan shares
# this same data_identifier, so only one preprocessing run is needed.
#
# Usage: sbatch scripts/slurm/preprocess_median_ds001.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_preproc_med
#SBATCH --output=experiments/nnunet/logs/preprocess_median_%j.out
#SBATCH --error=experiments/nnunet/logs/preprocess_median_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --partition=dios

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

echo "Job started : $(date) on $(hostname)"
echo "Resampling Dataset001 to MEDIAN spacing (plans nnUNetPlans_24G, 3d_fullres)"
echo " → data_identifier: nnUNetPlans_3d_fullres_median"

${PIXI} run nnUNetv2_preprocess \
    -d 1 \
    -plans_name nnUNetPlans_24G \
    -c 3d_fullres \
    -np 8

echo "✓ Median preprocessing complete: $(date)"
echo "  Output: ${nnUNet_preprocessed}/Dataset001_PancreasMultilabel/nnUNetPlans_3d_fullres_median/"