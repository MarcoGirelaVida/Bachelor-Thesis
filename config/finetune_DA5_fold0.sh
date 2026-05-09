#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: nnUNetTrainer1e3_250e_DA5, 3d_fullres, fold 0
# Fine-tuning from Dataset999 pretrained weights with heavy DA5 augmentation.
# order_data=3 (cubic), order_seg=1 (linear / soft-label edges)
#
# Usage:
#   bash scripts/launch.sh config/finetune_DA5_fold0.sh train
#   bash scripts/launch.sh config/finetune_DA5_fold0.sh all
# ──────────────────────────────────────────────────────────────────────────────

# ── Experiment identity ───────────────────────────────────────────────────────
EXPERIMENT_NAME="finetune_DA5_fold0"

DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer1e3_250e_DA5"
PLANS="nnUNetResEncUNetLPlans"

# Pretrained weights from Dataset999 (set after nnUNet_results is exported by train.sh)
PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"

CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"
INFER_NODE="dionisio"
EVAL_NODE="hera"

N_GPUS=1
TRAIN_MEM="32G"
INFER_MEM="96G"
EVAL_MEM="16G"

TRAIN_TIME="48:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
