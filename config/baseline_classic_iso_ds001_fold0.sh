#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Experiment config: CLASSIC nnU-Net baseline — ISOTROPIC 1x1x1 spacing
#
# Identical recipe to baseline_classic_ds001_fold0.sh, the ONLY difference being
# the target spacing is forced to 1x1x1 mm (via -overwrite_target_spacing 1 1 1
# during planning) so the two runs can be compared directly.
#   - Trainer : nnUNetTrainer_250epochs  (base nnUNetTrainer, epochs=250)
#   - Plans   : nnUNetPlans_24G_iso      (base PlainConvUNet, 1x1x1 spacing,
#               re-planned for 24 GB → patch [112,256,256], batch_size 2)
#   - Dataset : Dataset001_PancreasMultilabel  (plain, uncropped)
#   - Splits  : stratified kfold_cv.json fold 0 (setup_splits.py)
#
# NOTE: data must be preprocessed for these plans first:
#   sbatch scripts/slurm/preprocess_iso_ds001.sh
# (training is chained on it via a SLURM dependency by the operator).
#
# Usage:
#   bash scripts/launch.sh config/baseline_classic_iso_ds001_fold0.sh train
#   bash scripts/launch.sh config/baseline_classic_iso_ds001_fold0.sh infer_evaluate
# ──────────────────────────────────────────────────────────────────────────────

# ── Experiment identity ───────────────────────────────────────────────────────
EXPERIMENT_NAME="baseline_classic_iso_ds001_fold0"

DATASET_ID=1
DATASET_NAME="Dataset001_PancreasMultilabel"

CONFIG="3d_fullres_iso"
FOLD=0                         # stratified fold 0 from data/metadata/splits/kfold_cv.json
TRAINER="nnUNetTrainer_250epochs"
PLANS="nnUNetBaselinesPlans"   # consolidated plans; config 3d_fullres_iso = 1x1x1 PlainConvUNet

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
# Training needs a 24 GB GPU (24 GB re-plan) → dionisio or hera.
# Inference fits on the smaller cards → atenea/titan/zeus, freeing the 24 GB nodes.
TRAIN_NODE="dionisio"
INFER_NODE="atenea"
EVAL_NODE=""                   # CPU-only → empty = any free node (never waits on a GPU)

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="72:00:00"          # 250 epochs of 1x1x1 needs >48h; resumes with --c
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
