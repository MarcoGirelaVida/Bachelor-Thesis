#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# ENSEMBLE uncertainty (Median 4-fold vs ISO 4-fold), ds004, test set only.
# Runs scripts/predict_ensemble_uncertainty.py via the infer_ensemble_uncertainty
# step. Both ensembles are the *plain* 1e3_250e ResEnc-L trainer, differing only
# in target spacing (ResEncLMedian vs ResEncLISO) — so the between-model
# disagreement isolates the spacing assumption. Median is the deliverable/winner
# (see the CV-winner-flip note); ISO is the contrast model.
#
# Submit:  bash scripts/launch.sh config/unc_ensemble_median_vs_iso_ds004.sh infer_ensemble_uncertainty
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="unc_ensemble_median_vs_iso_ds004"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"
CONFIG="3d_fullres"
FOLD=0                       # unused by the ensemble step; kept for launcher compatibility

# The two ensembles (model subdir names under nnUNet_results/${DATASET_NAME}/).
MEDIAN_MODEL="nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres"
ISO_MODEL="nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres"

# Ensemble-uncertainty tunables (consumed by scripts/slurm/infer_ensemble_uncertainty.sh)
ENS_FOLDS="0 1 2 3"
ENS_CHECKPOINT="checkpoint_final"
ENS_CROP_MARGIN=32

# TRAINER/PLANS/CHECKPOINT kept so launch.sh can source the config without error.
TRAINER="nnUNetTrainer1e3_250e"
PLANS="ResEncLMedian"
PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_final.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
# GPU-only, sliding-window inference (VRAM bounded by patch size, not image);
# atenea is the usual infer node. Two families × 4 folds × 28 test cases with
# mirror TTA ≈ a couple of hours. RAM: preprocessing two families + full-res
# softmax export → give 32 GB.
TRAIN_NODE="dionisio"
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="08:00:00"
EVAL_TIME="02:00:00"
