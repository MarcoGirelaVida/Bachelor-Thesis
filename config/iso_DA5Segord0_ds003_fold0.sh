#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: ResEncL + DA5Segord0 + 1x1x1 isotropic, Dataset003 (label crop), fold 0
# Fine-tuning from Dataset999 pretrained weights.
# Dataset003: tightly cropped using label bounding box + 30 vox padding (~227x168 vox native).
# Note: 6-stage architecture → perfect weight transfer from Dataset999 (also 6 stages).
#       Batch size 4 (vs 2 for DS001/002) due to smaller image size.
#
# Usage:
#   bash scripts/launch.sh config/iso_DA5Segord0_ds003_fold0.sh train
#   bash scripts/launch.sh config/iso_DA5Segord0_ds003_fold0.sh all
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="iso_DA5Segord0_ds003_fold0"

DATASET_ID=3
DATASET_NAME="Dataset003_PancreasMultilabelLabelCropped"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer1e3_250e_DA5Segord0"
PLANS="nnUNetResEncUNetLPlans"

PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"

CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"
INFER_NODE="dionisio"
EVAL_NODE="hera"

N_GPUS=1
TRAIN_MEM="24G"
INFER_MEM="96G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"  # 4 days — association max; resume with --c if needed
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
