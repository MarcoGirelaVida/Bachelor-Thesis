#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# TTA ABLATION — the SELECTED model (ds004 fine-tune, Median plan, no DA5, PolyLR)
# re-inferred with test-time augmentation DISABLED, fold 1.
#
# nnU-Net mirrors along every spatial axis at predict time by default (8x forward
# passes). This arm turns that off and changes NOTHING else — same checkpoint_best,
# same LCC postprocessing (POSTPROCESS_LABELS default 2) — so the contrast against
# ds004_ft_median_plain_poly_fold1 isolates TTA and nothing but TTA.
#
# DISABLE_TTA=1 appends __nott to the run tag (own predictions dir) and to the
# MLflow run name via --run_suffix; EVAL_FRESH_RUN=1 keeps it off the training run.
# Inference only: no training.
#   bash scripts/launch.sh config/tta_ablation/ds4_nott_ft_median_plain_poly_fold1.sh infer_evaluate
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="nott_ds004_ft_median_plain_poly_fold1"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=1
TRAINER="nnUNetTrainer1e3_250e"
PLANS="ResEncLMedian"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"
DISABLE_TTA=1
EVAL_FRESH_RUN=1

TRAIN_NODE="dionisio"; INFER_NODE="atenea"; EVAL_NODE=""
N_GPUS=1
TRAIN_MEM="48G"; INFER_MEM="32G"; EVAL_MEM="16G"
TRAIN_TIME="48:00:00"; INFER_TIME="12:00:00"; EVAL_TIME="02:00:00"
