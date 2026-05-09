#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: nnUNetTrainerDiceFocal, 3d_fullres, fold 0 (baseline)
#
# How to use:
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh train
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh infer
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh evaluate
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh all   # train→infer→eval
#
# To run a new experiment: copy this file, rename it, change the fields below.
# Never edit scripts/slurm/train.sh or infer.sh or evaluate.sh directly.
# ──────────────────────────────────────────────────────────────────────────────

# ── Experiment identity ───────────────────────────────────────────────────────
EXPERIMENT_NAME="baseline_fold0"

DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"

# nnU-Net configuration
CONFIG="3d_fullres"            # 3d_fullres | 3d_lowres | 3d_cascade_fullres
FOLD=0                         # Use fold 0 from data/metadata/splits/kfold_cv.json
TRAINER="nnUNetTrainerDiceFocal"
PLANS="nnUNetPlans"

# Optional: path to a pretrained checkpoint. Leave empty ("") for training from scratch.
PRETRAINED_WEIGHTS=""

# Which checkpoint to use for inference and evaluation
CHECKPOINT="checkpoint_best.pth"   # checkpoint_best.pth | checkpoint_final.pth

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"
INFER_NODE="dionisio"
EVAL_NODE="hera"

N_GPUS=2
TRAIN_MEM="96G"
INFER_MEM="96G"
EVAL_MEM="16G"

TRAIN_TIME="48:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
