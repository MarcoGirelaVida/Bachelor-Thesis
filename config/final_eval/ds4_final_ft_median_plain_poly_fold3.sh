#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Final-checkpoint infer+eval of the SELECTED model (ds004 fine-tune, Median plan,
# no DA5, PolyLR) — fold 3. Extends the best-vs-final checkpoint comparison,
# which until now only covered the from-scratch runs.
#
# Inference only: no training. The __final run tag gives it its own predictions
# dir and EVAL_FRESH_RUN=1 gives it its own MLflow run, so the best-checkpoint
# results of ds004_ft_median_plain_poly_fold3 are never overwritten.
#   bash scripts/launch.sh config/final_eval/ds4_final_ft_median_plain_poly_fold3.sh infer_evaluate
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="finaleval_ds004_ft_median_plain_poly_fold3"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=3
TRAINER="nnUNetTrainer1e3_250e"
PLANS="ResEncLMedian"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_final.pth"
EVAL_FRESH_RUN=1

TRAIN_NODE="dionisio"; INFER_NODE="atenea"; EVAL_NODE=""
N_GPUS=1
TRAIN_MEM="48G"; INFER_MEM="32G"; EVAL_MEM="16G"
TRAIN_TIME="48:00:00"; INFER_TIME="12:00:00"; EVAL_TIME="02:00:00"
