#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 fine-tune from Dataset999 (ISO-pretrained ResEnc-L) — ISO, PolyLR+warmup.
# AUGMENTATION ABLATION: DA5Segord0 (nearest-neighbor interpolation for the
# SEGMENTATION only in the spatial transform; image keeps smooth interpolation)
# instead of the winner's default DA5. Identical to the winning recipe
# (ds004_ft_iso_da5_polylrlin_fold0) except the DA base, so any metric delta is
# attributable to the augmentation interpolation. Baseline = ds004_ft_iso_da5_polylrlin.
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="ds004_ft_iso_da5segord0_polylrlin_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer1e3_250e_DA5Segord0_polylrlin"
PLANS="ResEncLISO"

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
