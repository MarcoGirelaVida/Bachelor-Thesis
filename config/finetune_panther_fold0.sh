#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: nnUNetTrainer1e3, nnUNetResEncUNetLPlans, fold 0
# Fine-tuning from Dataset999 PANTHER pretrained weights on the full 88-case
# Dataset002, using the stratified fold 0 (66/22) written by setup_splits.py.
#
# This is the CORRECT fold-0 PANTHER finetune (the old fold-3 run was a random-
# split accident and has been removed). No checkpoint exists yet — run `train`
# (or `all`) to produce it.
#
# Usage:
#   bash scripts/launch.sh config/finetune_panther_fold0.sh train
#   bash scripts/launch.sh config/finetune_panther_fold0.sh all
# ──────────────────────────────────────────────────────────────────────────────

# ── Experiment identity ───────────────────────────────────────────────────────
EXPERIMENT_NAME="finetune_panther_fold0"

DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer1e3"
PLANS="nnUNetResEncUNetLPlans"

PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"

CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
# Training needs a 24 GB GPU (ResEnc-L) → dionisio/hera. Inference fits on the
# smaller cards → titan. Eval is CPU-only → any free node (empty EVAL_NODE).
TRAIN_NODE="dionisio"
INFER_NODE="titan"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="48:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
