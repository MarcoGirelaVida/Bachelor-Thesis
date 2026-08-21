#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 fine-tune from Dataset999 — TRUE cross-validated winner base (plain/Median).
# AUGMENTATION: DA5Segord0 (nearest interp for seg only) added to the winner spacing.
# Re-based onto the winner recipe after 4-fold CV overturned the fold-0 ranking:
# nnUNetTrainer1e3_250e (plain aug, default PolyLR) on ResEncLMedian. dionisio (hera faulty).
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="ds004_ft_median_da5segord0_fold3"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=3
TRAINER="nnUNetTrainer1e3_250e_DA5Segord0"
PLANS="ResEncLMedian"

PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="48:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"

# fold 3 generated 2026-08-18 from ds004_ft_median_da5segord0_fold1.sh (FOLD 1->3). Completes this arm to
# the full 4-fold CV; it was one of the strong 2-fold arms. dionisio-only: hera driver broken.
