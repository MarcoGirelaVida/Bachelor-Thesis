#!/bin/bash
#SBATCH --job-name=nnunet_evaluate
#SBATCH --output=experiments/nnunet/logs/evaluate_%j.out
#SBATCH --error=experiments/nnunet/logs/evaluate_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=hera
# CPU-only — no GPU needed for evaluation

set -euo pipefail

# Use absolute path for pixi to bypass PATH issues on compute nodes
PIXI="/home/mgirela/.pixi/bin/pixi"

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
echo "Project root (from SLURM_SUBMIT_DIR): ${PROJECT_ROOT}"
echo "Job started:  $(date)"

# ─── nnUNet environment variables ─────────────────────────────────────────────
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

DATASET_DIR="${nnUNet_raw}/Dataset001_PancreasMultilabel"
GT_FOLDER="${PROJECT_ROOT}/experiments/nnunet/test_labels" # only test labels for evaluation
PRED_FOLDER="${PROJECT_ROOT}/experiments/nnunet/predictions/fold_0"
DATASET_JSON="${DATASET_DIR}/dataset.json"
PLANS_JSON="${nnUNet_results}/Dataset001_PancreasMultilabel/nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json"
OUTPUT_JSON="${PROJECT_ROOT}/experiments/nnunet/predictions/fold_0/test_set_metrics.json"

mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "GT folder:   ${GT_FOLDER}"
echo "Pred folder: ${PRED_FOLDER}"
echo ""

# ─── Evaluate ─────────────────────────────────────────────────────────────────
# nnUNetv2_evaluate_folder computes Dice, IoU, HD95 per class.
# It expects GT and predictions to have matching filenames.
echo "Running nnUNetv2_evaluate_folder ..."
${PIXI} run -e nnunet nnUNetv2_evaluate_folder \
    "${GT_FOLDER}" \
    "${PRED_FOLDER}" \
    -djfile "${DATASET_JSON}" \
    -pfile  "${PLANS_JSON}" \
    -o      "${OUTPUT_JSON}"

echo ""
echo "✓ Evaluation complete: $(date)"
echo ""
echo "Results written to: ${OUTPUT_JSON}"
echo ""
echo "Quick summary (per-class Dice):"
${PIXI} run -e default python3 - <<'EOF'
import json, sys, os
results_path = os.environ.get("OUTPUT_JSON", "")
# fallback: find it from SLURM job
import glob
candidates = glob.glob(
    os.path.expandvars("${PROJECT_ROOT}/experiments/nnunet/predictions/fold_0/test_set_metrics.json")
)
if not candidates:
    print("  Could not locate results JSON automatically.")
    sys.exit(0)
with open(candidates[0]) as f:
    data = json.load(f)
# nnUNetv2 summary structure
metrics = data.get("metric_per_case", data.get("foreground_mean", {}))
print(f"\n  Results from: {candidates[0]}")
if "foreground_mean" in data:
    for label, vals in data["foreground_mean"].items():
        print(f"  {label:15s}: Dice={vals.get('Dice', 'N/A'):.4f}  HD95={vals.get('HD95', 'N/A')}")
EOF
