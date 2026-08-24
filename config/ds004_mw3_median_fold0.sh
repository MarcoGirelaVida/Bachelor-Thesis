#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 MULTI-WINDOW input (3 ch): identity + soft-tissue [0,200] HU + vessel [100,409] HU.
# Tests whether widening pancreas/tumour contrast (the stock 446 HU window gives the
# 20-40 HU parenchyma-vs-PDAC difference only ~0.4 sigma) helps, WITHOUT sacrificing the
# high-HU range the veins/arteries classes need.
#
# Continues the TRUE cross-validated winner (plain aug / PolyLR / 1e-3 on
# ResEncLMedian) from its OWN fold-0 checkpoint_final, so the split is unchanged and
# no validation case leaks. Reuses the existing nnUNetPlans_3d_fullres_median
# preprocessed data — the HU re-windowing happens inside the network, so there is
# NOTHING to re-preprocess and inference still consumes ordinary 1-channel CT.
#
# NOTE this is an independent model: a distinct TRAINER name gives it its own
# results dir and therefore its own MLflow run. It must never be reported as a
# result of nnUNetTrainer1e3_250e__ResEncLMedian.
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="ds004_mw3_median_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer1e3_250e_MultiWindow"
PLANS="ResEncLMedian"

PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset004_PancreasMultilabelCropped2/nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres/fold_0/checkpoint_final.pth"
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
