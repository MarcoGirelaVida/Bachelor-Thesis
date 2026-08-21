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
TRAIN_NODE="dionisio"      # was hera (repointed 2026-08-18, driver broken); 24 GB plan needs dionisio
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"

# TRAIN_NODE repointed hera -> dionisio 2026-08-18: hera still fails CUDA init
# (Error 804 / NVML driver-library version mismatch, smoke test job 164333) and this
# plan needs a 24 GB card, so dionisio is the only node that can hold it. Note this run
# ORIGINALLY trained on hera; MLflow keeps the true node in each run's `node` tag.
