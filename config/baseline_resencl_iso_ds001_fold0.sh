#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: CLASSIC recipe + ResEnc-L architecture + ISOTROPIC 1x1x1
#
# Same as baseline_resencl_ds001_fold0.sh but with target spacing forced to
# 1x1x1 mm. Together the four baselines form a 2x2 grid:
#   {PlainConvUNet, ResEnc-L} x {median spacing, 1x1x1}.
#   - Trainer : nnUNetTrainer_250epochs  (base nnUNetTrainer, epochs=250)
#   - Plans   : nnUNetResEncLPlans_24G_iso  (ResidualEncoderUNet, 1x1x1, 24 GB).
#               data_identifier repointed to nnUNetPlans_24G_iso_3d_fullres so it
#               reuses the iso data already preprocessed for the classic-iso run.
#   - Dataset : Dataset001_PancreasMultilabel  (plain, uncropped)
#   - Splits  : stratified kfold_cv.json fold 0 (setup_splits.py)
#
# Usage:
#   bash scripts/launch.sh config/baseline_resencl_iso_ds001_fold0.sh all
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="baseline_resencl_iso_ds001_fold0"

DATASET_ID=1
DATASET_NAME="Dataset001_PancreasMultilabel"

CONFIG="3d_fullres_resenc_iso"
FOLD=0
TRAINER="nnUNetTrainer_250epochs"
PLANS="nnUNetBaselinesPlans"   # consolidated plans; config 3d_fullres_resenc_iso = 1x1x1 ResEnc-L

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"          # 24 GB node (distributed: ResEnc-median uses hera)
INFER_NODE="atenea"            # inference fits on the smaller cards
EVAL_NODE=""                   # CPU-only → empty = any free node

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"          # heaviest run (big net + 1x1x1). Resumes with --c if it times out.
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
