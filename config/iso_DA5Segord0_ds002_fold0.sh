#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: ResEncL + DA5Segord0 + 1x1x1 isotropic, Dataset002 (HU-threshold crop), fold 0
# Fine-tuning from Dataset999 pretrained weights.
# Dataset002: body-cropped via HU < -500 threshold (~460x350 vox native).
#
# Usage:
#   bash scripts/launch.sh config/iso_DA5Segord0_ds002_fold0.sh train
#   bash scripts/launch.sh config/iso_DA5Segord0_ds002_fold0.sh all
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="iso_DA5Segord0_ds002_fold0"

DATASET_ID=2
DATASET_NAME="Dataset002_PancreasMultilabelCropped"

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
TRAIN_MEM="32G"
INFER_MEM="96G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"  # 4 days — association max; resume with --c if needed
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
