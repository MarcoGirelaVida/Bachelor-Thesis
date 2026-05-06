#!/bin/bash
#SBATCH --job-name=infer_eval
#SBATCH --output=experiments/nnunet/logs/infer_eval_%j.out
#SBATCH --error=experiments/nnunet/logs/infer_eval_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --partition=dios
#SBATCH --nodelist=dionisio

set -euo pipefail

PIXI="/home/mgirela/.pixi/bin/pixi"
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

export nnUNet_compile=F
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"
export PYTHONPATH="${PROJECT_ROOT}"

DATASET_ID=002
DATASET_NAME="Dataset002_PancreasMultilabelCropped"
CONFIG="3d_fullres"
PLANS="nnUNetResEncUNetLPlans"
FOLD=0

INPUT_DIR_TS="${nnUNet_raw}/${DATASET_NAME}/imagesTs"
INPUT_DIR_VAL="${nnUNet_raw}/${DATASET_NAME}/imagesVal"
mkdir -p "${PROJECT_ROOT}/experiments/nnunet/logs"

trainers=(
    "nnUNetTrainer1e3_250e_DA5"
    "nnUNetTrainer1e3_250e_DA5ord0"
    "nnUNetTrainer1e3_250e_DA5Segord0"
)

for TRAINER in "${trainers[@]}"; do
    FOLD_DIR="${nnUNet_results}/${DATASET_NAME}/${TRAINER}__${PLANS}__${CONFIG}/fold_${FOLD}"
    
    # Identify which checkpoints to evaluate
    ckpts_to_eval=("checkpoint_best.pth")
    if [ -f "${FOLD_DIR}/checkpoint_final.pth" ]; then
        ckpts_to_eval+=("checkpoint_final.pth")
    elif [ -f "${FOLD_DIR}/checkpoint_latest.pth" ]; then
        ckpts_to_eval+=("checkpoint_latest.pth")
    fi

    for CKPT in "${ckpts_to_eval[@]}"; do
        CKPT_PREFIX="${CKPT%.*}" # Remove .pth
        
        # 1. VALIDATION
        # 2. TEST SET INFERENCE (FULL SIZE IMAGES)
        INPUT_DIR_TS="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw/Dataset001_PancreasMultilabel/imagesTs"
        OUTPUT_TAG_TS="${TRAINER}_${PLANS}_${CONFIG}_fold${FOLD}_${CKPT_PREFIX}_TS"
        OUTPUT_DIR_TS="${PROJECT_ROOT}/experiments/nnunet/predictions/${OUTPUT_TAG_TS}"
        mkdir -p "${OUTPUT_DIR_TS}"

        echo "====================================================="
        echo "Running TEST INFERENCE for ${TRAINER} with ${CKPT}"
        echo "====================================================="

        ${PIXI} run nnUNetv2_predict \
            -i  "${INPUT_DIR_TS}" \
            -o  "${OUTPUT_DIR_TS}" \
            -d  "${DATASET_ID}" \
            -c  "${CONFIG}" \
            -p  "${PLANS}" \
            -tr "${TRAINER}" \
            -chk "${CKPT}" \
            -f  "${FOLD}" \
            --save_probabilities

        echo "====================================================="
        echo "Running Evaluation for ${TRAINER} with ${CKPT} (Test Set)"
        echo "====================================================="
            
        echo "Running custom challenge metrics for Test Set..."
        ${PIXI} run python scripts/evaluate_panther_metrics.py \
            --gt_dir "${PROJECT_ROOT}/data/raw/labelsTr" \
            --pred_dir "${OUTPUT_DIR_TS}" \
            --out "${OUTPUT_DIR_TS}/custom_metrics_tumor.json"

        echo "Uploading Test metrics to MLflow..."
        ${PIXI} run python scripts/upload_inference_metrics_to_mlflow.py \
            --pred_dir "${OUTPUT_DIR_TS}" \
            --fold_dir "${FOLD_DIR}" \
            --ckpt_name "${CKPT}_TS"
            
    done
done

echo "All predictions and evaluations finished successfully!"
