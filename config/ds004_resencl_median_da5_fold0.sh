#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 ResEnc-L + DA5 augmentation suite, MEDIAN, from scratch, 1000 epochs.
# Trainer nnUNetTrainerDA5 (inherits 1000 epochs). Plans ResEncLMedian. 24 GB node.
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="ds004_resencl_median_da5_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainerDA5"
PLANS="ResEncLMedian"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="hera"
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
