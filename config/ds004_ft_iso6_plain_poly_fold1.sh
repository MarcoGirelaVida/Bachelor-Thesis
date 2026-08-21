#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 fine-tune — ISOTROPIC 1x1x1 spacing with the encoder CAPPED AT 6 STAGES.
#
# THE POINT: the Dataset999 pretrained ResEnc-L backbone has exactly 6 encoder
# stages. At 1x1x1 the stock ResEncL planner emits 7, so stage 7 + the shifted
# decoder are randomly initialised (partial 6->7 load). ResEncLISO6 caps the depth
# at 6 (planner nnUNetPlannerResEncL_6stage, UNet_max_numpool=5), giving a CLEAN
# 6->6 transfer at isotropic spacing.
#
# This isolates the open question — is Median beating ISO because of the spacing,
# or because Median happens to match the backbone's depth? The architecture here is
# BYTE-IDENTICAL to ResEncLMedian:
#     n_stages 6 | features [32,64,128,256,320,320]
#     strides [111],[222],[222],[222],[222],[122] | kernels all [3,3,3]
# so spacing (1.0/1.0/1.0 vs 1.018/0.81/0.81) is the ONLY variable.
#   ISO6 ~ Median  -> stage-count / transfer quality was the cause
#   ISO6 ~ ISO     -> median spacing itself was the cause
#
# Reference points (4-fold test tumour Dice): Median 0.6198, ISO(7-stage) 0.5343.
#
# NO RE-PREPROCESSING: spacing is unchanged from ResEncLISO, so data_identifier is
# pointed at the existing nnUNetPlans_3d_fullres_iso folder. Patch stayed [112,256,256]
# and bs 2 — dropping stage 7 frees almost no VRAM (320ch @ 7x4x4 is negligible).
#
# 250 epochs, lr 1e-3, PolyLR (no warmup) — matches ds004_ft_median_plain_poly_*.
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="ds004_ft_iso6_plain_poly_fold1"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=1
TRAINER="nnUNetTrainer1e3_250e"
PLANS="ResEncLISO6"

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
