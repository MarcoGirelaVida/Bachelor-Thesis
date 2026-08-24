#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 CONTROL for the multi-window experiment: same recipe, same +250 epochs,
# SINGLE channel. Without this arm, any multi-window gain is confounded with simply
# having trained 500 epochs instead of 250. Read mw3/mw1 only against THIS number.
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
EXPERIMENT_NAME="ds004_mwctrl_median_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer1e3_250e_ContCtrl"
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
