#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: CLASSIC nnU-Net baseline
#
# Pure vanilla nnU-Net recipe — NO DA5, NO pretrained weights, NO custom LR
# scheduler, NO ResEnc, NO custom loss, NO special/cropped dataset.
#   - Trainer : nnUNetTrainer_250epochs  (base nnUNetTrainer: SGD + PolyLR +
#               DiceCE loss + standard data augmentation; only epochs=250)
#   - Plans   : nnUNetPlans_24G          (base PlainConvUNet, re-planned with
#               -gpu_memory_target 24 so the model fills the 24 GB GPU.
#               MEDIAN spacing [1.018,0.806,0.806], patch [64,320,320], bs 2.
#               data_identifier = nnUNetPlans_3d_fullres_median (a dedicated
#               median-resampled folder; the default nnUNetPlans_3d_fullres data
#               is isotropic and is NOT reused here).
#   - Dataset : Dataset001_PancreasMultilabel  (plain, uncropped)
#   - Splits  : stratified kfold_cv.json fold 0 (written by setup_splits.py,
#               NOT nnU-Net's default random split)
#
# Usage:
#   bash scripts/launch.sh config/baseline_classic_ds001_fold0.sh train
#   bash scripts/launch.sh config/baseline_classic_ds001_fold0.sh infer_evaluate
# ──────────────────────────────────────────────────────────────────────────────

# ── Experiment identity ───────────────────────────────────────────────────────
EXPERIMENT_NAME="baseline_classic_ds001_fold0"

DATASET_ID=1
DATASET_NAME="Dataset001_PancreasMultilabel"

# nnU-Net configuration
CONFIG="3d_fullres"
FOLD=0                         # stratified fold 0 from data/metadata/splits/kfold_cv.json
TRAINER="nnUNetTrainer_250epochs"
PLANS="nnUNetBaselinesPlans"   # consolidated plans; config 3d_fullres = median PlainConvUNet (24 GB)

# Train from scratch — no pretrained weights.
PRETRAINED_WEIGHTS=""

# Which checkpoint to use for inference and evaluation
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
# Only hera/dionisio have GPUs with 24+ GB VRAM (required by the 24 GB plans).
# Training needs a 24 GB GPU (24 GB re-plan) → dionisio or hera.
# Inference fits on the smaller cards → atenea/titan/zeus, freeing the 24 GB nodes.
TRAIN_NODE="dionisio"
INFER_NODE="atenea"
EVAL_NODE=""                   # CPU-only → empty = any free node (never waits on a GPU)

N_GPUS=1                       # single 24 GB GPU is enough with this plan
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="48:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
