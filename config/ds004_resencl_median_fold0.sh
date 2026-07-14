#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 (cropped2) ResEnc-L, MEDIAN spacing, from scratch, 1000 epochs (base nnUNetTrainer).
# Plans ResEncLMedian -> data nnUNetPlans_3d_fullres_median (patch 96x224x320). 24 GB node.
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="ds004_resencl_median_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer"
PLANS="ResEncLMedian"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="hera"          # plain trainer (no heavy DA) → hera; frees dionisio for DA5-iso, runs in parallel
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
