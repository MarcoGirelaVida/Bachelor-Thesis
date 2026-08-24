#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# ENSEMBLE uncertainty, PER-CLASS re-run (adds tumor-specific channels).
# Same two ensembles as unc_ensemble_median_vs_iso_ds004.sh, but the extended
# scripts/predict_ensemble_uncertainty.py also saves, per foreground class
# (1=pancreas 2=tumor 3=veins 4=arteries): binary entropy, 8-member variance
# (epistemic), inter-model |Δ|, and the mean class prob. Writes to a separate
# "_perclass" output tag so the validated first run is untouched.
#
# Submit: bash scripts/launch.sh config/unc_ensemble_median_vs_iso_ds004_perclass.sh infer_ensemble_uncertainty
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="unc_ensemble_median_vs_iso_ds004_perclass"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"
CONFIG="3d_fullres"
FOLD=0

MEDIAN_MODEL="nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres"
ISO_MODEL="nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres"

ENS_FOLDS="0 1 2 3"
ENS_CHECKPOINT="checkpoint_final"
ENS_CROP_MARGIN=32
ENS_OUT_SUFFIX="_perclass"     # -> uncertainty_ensemble/..._checkpoint_final_perclass/test

TRAINER="nnUNetTrainer1e3_250e"
PLANS="ResEncLMedian"
PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_final.pth"

TRAIN_NODE="dionisio"
INFER_NODE="titan"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="08:00:00"
EVAL_TIME="02:00:00"
