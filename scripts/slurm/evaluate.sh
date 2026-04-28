#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Evaluate nnUNet predictions against ground-truth labels.
# Computes Dice, IoU, and HD95 per class via nnUNetv2_evaluate_folder.
# CPU-only — no GPU needed.
#
# Usage: sbatch scripts/slurm/evaluate.sh
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=nnunet_eval
#SBATCH --output=experiments/nnunet/logs/evaluate_%j.out
#SBATCH --error=experiments/nnunet/logs/evaluate_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera

set -euo pipefail

PIXI="/home/mgirela/.pixi/bin/pixi"
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

# ── USER CONFIG ────────────────────────────────────────────────────────────────
DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
CONFIG="3d_cascade_fullres"
FOLD=0
TRAINER="nnUNetTrainerDiceFocal"
OUTPUT_TAG="${TRAINER}_${CONFIG}_fold${FOLD}"
# ──────────────────────────────────────────────────────────────────────────────

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

DATASET_DIR="${nnUNet_raw}/${DATASET_NAME}"
PRED_FOLDER="${PROJECT_ROOT}/experiments/nnunet/predictions/${OUTPUT_TAG}"
DATASET_JSON="${DATASET_DIR}/dataset.json"
PLANS_JSON="${nnUNet_results}/${DATASET_NAME}/${TRAINER}__nnUNetPlans__${CONFIG}/plans.json"
OUTPUT_JSON="${PRED_FOLDER}/summary.json"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "Predictions : ${PRED_FOLDER}"
echo "Plans JSON  : ${PLANS_JSON}"
echo ""

${PIXI} run nnUNetv2_evaluate_folder \
    "${DATASET_DIR}/labelsTs" \
    "${PRED_FOLDER}" \
    -djfile "${DATASET_JSON}" \
    -pfile  "${PLANS_JSON}" \
    -o      "${OUTPUT_JSON}"

echo ""
echo "✓ Evaluation complete: $(date)"
echo "  Results written to: ${OUTPUT_JSON}"
echo ""

# Quick summary printed inline
${PIXI} run python - << 'EOF'
import json, sys
from pathlib import Path
import os

results_path = Path(os.environ.get("OUTPUT_JSON", ""))
# Fall back to known location if env var is not set in this context
if not results_path.exists():
    pred_folder = Path(os.environ.get("PRED_FOLDER", ""))
    results_path = pred_folder / "summary.json"

if not results_path.exists():
    print("  Could not locate summary.json")
    sys.exit(0)

with open(results_path) as f:
    data = json.load(f)

print("\n  Per-class results (foreground mean):")
fg = data.get("foreground_mean", {})
for label, vals in fg.items():
    dice = vals.get("Dice", float("nan"))
    hd95 = vals.get("HD95", float("nan"))
    print(f"    {label:15s}: Dice={dice:.4f}  HD95={hd95:.1f}")
EOF

echo ""
echo "Running custom challenge metrics (Surface Distance)..."
${PIXI} run python scripts/evaluate_custom.py \
    --gt_dir "${DATASET_DIR}/labelsTs" \
    --pred_dir "${PRED_FOLDER}" \
    --output "${PRED_FOLDER}/custom_metrics_tumor.json"
