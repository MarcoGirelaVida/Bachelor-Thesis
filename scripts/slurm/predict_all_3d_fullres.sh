#!/bin/bash
#SBATCH --job-name=nnunet_infer_eval
#SBATCH --output=experiments/nnunet/logs/infer_eval_%j.out
#SBATCH --error=experiments/nnunet/logs/infer_eval_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --partition=dios

# ==============================================================================
# USER CONFIG
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"
export nnUNet_compile=F

DATASET_ID=002
INPUT_FOLDER="${nnUNet_raw}/Dataset002_PancreasMultilabelCropped/imagesTs"

# Use the cropped labels which match the model's coordinate system
LABELS_FOLDER="${PROJECT_ROOT}/data/cropped/labelsTr"

PRED_BASE="${PROJECT_ROOT}/experiments/nnunet/predictions"
export EVAL_BASE="${PROJECT_ROOT}/experiments/nnunet/evaluations"
PANTHER_EVAL="${PROJECT_ROOT}/scripts/evaluate_panther_metrics.py"
MLFLOW_URI="file://${PROJECT_ROOT}/experiments/mlruns"
DATASET_JSON="${nnUNet_raw}/Dataset002_PancreasMultilabelCropped/dataset.json"
PLANS_JSON="${nnUNet_preprocessed}/Dataset002_PancreasMultilabelCropped/nnUNetPlans.json"

mkdir -p "${PRED_BASE}" "${EVAL_BASE}"
mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

echo "========================================================================"
echo " nnU-Net 3d_fullres — inference + evaluation (all models)"
echo " Job started : $(date)"
echo " Node        : $(hostname)"
echo "========================================================================"

# ------------------------------------------------------------------------------
# Helper: predict → multi-class Dice → Panther surface metrics, for one model.
# Skips prediction if the output dir already contains all 14 .nii.gz files.
# ------------------------------------------------------------------------------
run_predict_and_eval() {
    local TRAINER=$1
    local PLANS=$2
    local CONFIG=$3
    local FOLD=$4
    local CHK=$5      # e.g. checkpoint_best.pth
    local SUFFIX=$6   # human-readable label: best / latest

    local OUT_DIR="${PRED_BASE}/Dataset${DATASET_ID}_${TRAINER}_fold${FOLD}_${SUFFIX}"
    local EVAL_DIR="${EVAL_BASE}/Dataset${DATASET_ID}_${TRAINER}_fold${FOLD}_${SUFFIX}"
    mkdir -p "${OUT_DIR}" "${EVAL_DIR}"

    echo ""
    echo "------------------------------------------------------------------------"
    echo " Model  : ${TRAINER}"
    echo " Plans  : ${PLANS}  |  Config: ${CONFIG}  |  Fold: ${FOLD}"
    echo " Chkpt  : ${CHK}"
    echo " OutDir : ${OUT_DIR}"
    echo "------------------------------------------------------------------------"

    # --- Prediction (idempotent) ---
    local N_PRED
    N_PRED=$(find "${OUT_DIR}" -name "*.nii.gz" | wc -l)
    if [[ "${N_PRED}" -ge 14 ]]; then
        echo "[Prediction] Already complete (${N_PRED} .nii.gz). Skipping."
    else
        echo "[Prediction] Running nnUNetv2_predict..."
        ${PIXI} run nnUNetv2_predict \
            -i  "${INPUT_FOLDER}" \
            -o  "${OUT_DIR}" \
            -d  "${DATASET_ID}" \
            -c  "${CONFIG}" \
            -f  "${FOLD}" \
            -p  "${PLANS}" \
            -tr "${TRAINER}" \
            -chk "${CHK}" \
            --save_probabilities
        echo "[✓] Prediction done → ${OUT_DIR}"
    fi

    # --- Eval A: multi-class Dice + IoU via nnUNetv2_evaluate_folder ---
    echo "[Eval A] Computing multi-class Dice (nnUNet)..."
    ${PIXI} run nnUNetv2_evaluate_folder \
        "${LABELS_FOLDER}" \
        "${OUT_DIR}" \
        -djfile "${DATASET_JSON}" \
        -pfile  "${PLANS_JSON}" \
        -o      "${EVAL_DIR}/summary.json" \
        --chill
    echo "[✓] Multi-class Dice → ${EVAL_DIR}/summary.json"

    # --- Eval B: Panther challenge surface-distance metrics (all classes) ---
    echo "[Eval B] Computing Panther metrics (all classes)..."
    ${PIXI} run python3 "${PANTHER_EVAL}" \
        --pred_dir "${OUT_DIR}" \
        --gt_dir   "${LABELS_FOLDER}" \
        --out      "${EVAL_DIR}/panther_metrics.json"
    echo "[✓] Panther metrics → ${EVAL_DIR}/panther_metrics.json"
}

# ==============================================================================
# MODEL 1 — nnUNetTrainerDiceFocal  (nnUNetPlans, 3d_fullres, fold 0)
# ==============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════════════"
echo " MODEL 1 : nnUNetTrainerDiceFocal (fold 0)"
echo "════════════════════════════════════════════════════════════════════════"

run_predict_and_eval "nnUNetTrainerDiceFocal" "nnUNetPlans" "3d_fullres" "0" \
                     "checkpoint_best.pth"   "best"

run_predict_and_eval "nnUNetTrainerDiceFocal" "nnUNetPlans" "3d_fullres" "0" \
                     "checkpoint_latest.pth" "latest"

# ==============================================================================
# MODEL 2 — nnUNetTrainer1e3  (nnUNetResEncUNetLPlans, 3d_fullres, fold 3)
# ==============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════════════"
echo " MODEL 2 : nnUNetTrainer1e3 (fold 3)"
echo "════════════════════════════════════════════════════════════════════════"

run_predict_and_eval "nnUNetTrainer1e3" "nnUNetResEncUNetLPlans" "3d_fullres" "3" \
                     "checkpoint_best.pth"   "best"

run_predict_and_eval "nnUNetTrainer1e3" "nnUNetResEncUNetLPlans" "3d_fullres" "3" \
                     "checkpoint_latest.pth" "latest"

# ==============================================================================
# FINAL SUMMARY + MLFLOW UPLOAD
# ==============================================================================
echo ""
echo "========================================================================"
echo " FINAL SUMMARY + MLflow upload"
echo "========================================================================"

${PIXI} run python3 - <<PYEOF
import json, os, sys, math
from pathlib import Path
import mlflow

EVAL_BASE   = os.environ["EVAL_BASE"]
MLFLOW_URI  = "${MLFLOW_URI}"
EXPERIMENT  = "3d_fullres_test_evaluation"

CLASS_INFO = {"1": "pancreas", "2": "tumor", "3": "veins", "4": "arteries"}
PANTHER_KEYS = ["mean_dice", "mean_nsd5", "mean_masd", "mean_hd95", "volume_rmse"]

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT)

eval_dirs = sorted(Path(EVAL_BASE).glob("Dataset002_*"))
if not eval_dirs:
    print("No evaluation directories found.")
    sys.exit(0)

for d in eval_dirs:
    summary_path = d / "summary.json"
    panther_path = d / "panther_metrics.json"

    if not summary_path.exists() and not panther_path.exists():
        continue

    model_name = d.name
    print(f"\n{'='*70}")
    print(f" {model_name}")
    print(f"{'='*70}")

    metrics_to_log = {}

    # --- Load nnUNet Dice ---
    if summary_path.exists():
        with open(summary_path) as f:
            data = json.load(f)
        per_class = data.get("mean", {})
        fg_mean   = data.get("foreground_mean", {})
        print(f"\n  nnUNet Metrics:")
        print(f"  {'Class':<12} {'Dice':>7}  {'IoU':>7}")
        print(f"  {'-'*30}")
        for cid, cname in CLASS_INFO.items():
            m = per_class.get(cid, {})
            dice = m.get("Dice", float("nan"))
            iou  = m.get("IoU",  float("nan"))
            metrics_to_log[f"dice_{cname}"] = dice
            metrics_to_log[f"iou_{cname}"]  = iou
            print(f"  {cname:<12} {dice:>7.4f}  {iou:>7.4f}")
        
        fg_dice = fg_mean.get("Dice", float("nan"))
        metrics_to_log["fg_mean_dice"] = fg_dice
        print(f"  {'-'*30}")
        print(f"  {'FG mean':<12} {fg_dice:>7.4f}")

    # --- Load Panther Metrics ---
    if panther_path.exists():
        with open(panther_path) as f:
            pdata = json.load(f)
        per_class_p = pdata.get("per_class", {})
        fg_mean_p   = pdata.get("foreground_mean", {})
        print(f"\n  Panther Metrics (Dice / NSD@5 / MASD / HD95 / VolRMSE):")
        print(f"  {'Class':<12} {'Dice':>7}  {'NSD@5':>7}  {'MASD':>9}  {'HD95':>9}  {'VolRMSE':>10}")
        print(f"  {'-'*60}")
        for cid, cname in CLASS_INFO.items():
            cm = per_class_p.get(cid, {})
            row = f"  {cname:<12}"
            for k in PANTHER_KEYS:
                val = cm.get(k, float("nan"))
                metrics_to_log[f"panther_{cname}_{k}"] = val
                row += f"  {val:>7.4f}" if k != "volume_rmse" else f"  {val:>10.1f}"
            print(row)
        
        row = f"  {'FG mean':<12}"
        for k in PANTHER_KEYS:
            val = fg_mean_p.get(k, float("nan"))
            metrics_to_log[f"panther_fg_{k}"] = val
            row += f"  {val:>7.4f}" if k != "volume_rmse" else f"  {val:>10.1f}"
        print(f"  {'-'*60}")
        print(row)

    # --- MLflow Logging ---
    with mlflow.start_run(run_name=model_name):
        for k, v in metrics_to_log.items():
            if not math.isnan(v):
                mlflow.log_metric(k, v)
        if summary_path.exists():
            mlflow.log_artifact(str(summary_path), "eval")
        if panther_path.exists():
            mlflow.log_artifact(str(panther_path), "eval")
    print(f"\n  [MLflow] Logged results for {model_name}")

print("\n" + "="*70)
print(" Evaluation Complete.")
print("="*70)
PYEOF

echo ""
echo "========================================================================"
echo "✓ All tasks complete: $(date)"
echo "========================================================================"
