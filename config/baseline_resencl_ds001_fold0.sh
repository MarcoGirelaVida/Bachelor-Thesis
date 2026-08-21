#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: CLASSIC recipe + ResEnc-L architecture (median spacing)
#
# Same vanilla recipe as baseline_classic_ds001_fold0.sh (NO DA5, NO pretrained,
# NO custom LR, NO custom loss, NO special dataset), the ONLY change being the
# network: Residual Encoder U-Net (ResEnc-L preset, 24 GB target) instead of the
# PlainConvUNet.
#   - Trainer : nnUNetTrainer_250epochs  (base nnUNetTrainer, epochs=250)
#   - Plans   : nnUNetResEncLPlans_24G   (ResidualEncoderUNet, MEDIAN spacing
#               [1.018,0.806,0.806], nnUNetPlannerResEncL → 24 GB).
#               data_identifier repointed to nnUNetPlans_3d_fullres_median so it
#               shares the median data preprocessed for the classic-median run.
#               (The default nnUNetPlans_3d_fullres data is isotropic — not used.)
#   - Dataset : Dataset001_PancreasMultilabel  (plain, uncropped)
#   - Splits  : stratified kfold_cv.json fold 0 (setup_splits.py)
#
# Usage:
#   bash scripts/launch.sh config/baseline_resencl_ds001_fold0.sh all
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="baseline_resencl_ds001_fold0"

DATASET_ID=1
DATASET_NAME="Dataset001_PancreasMultilabel"

CONFIG="3d_fullres_resenc"
FOLD=0
TRAINER="nnUNetTrainer_250epochs"
PLANS="nnUNetBaselinesPlans"   # consolidated plans; config 3d_fullres_resenc = median ResEnc-L

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"          # 24 GB node (hera repointed 2026-08-18, driver broken)
INFER_NODE="atenea"            # inference fits on the smaller cards
EVAL_NODE=""                   # CPU-only → empty = any free node

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"          # ResEnc-L is heavier; 96h (association max). Resumes with --c if it times out.
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"

# TRAIN_NODE repointed hera -> dionisio 2026-08-18: hera still fails CUDA init
# (Error 804 / NVML driver-library version mismatch, smoke test job 164333) and this
# plan needs a 24 GB card, so dionisio is the only node that can hold it. Note this run
# ORIGINALLY trained on hera; MLflow keeps the true node in each run's `node` tag.
