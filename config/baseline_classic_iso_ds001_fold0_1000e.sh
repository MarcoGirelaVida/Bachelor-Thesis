#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Resume the 250-epoch baseline to 1000 epochs. The 250-epoch results dir was copied
# to nnUNetTrainer_1000epochs__... ; train.sh finds the epoch-250 checkpoint and
# continues (--c) with PolyLR rescaled to 1000 (warm restart). The original
# nnUNetTrainer_250epochs run + its evaluation are left intact for 250-vs-1000 comparison.
# PlainConvUNet, ISOTROPIC 1x1x1, 24 GB re-plan.
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="baseline_classic_iso_ds001_fold0_1000e"

DATASET_ID=1
DATASET_NAME="Dataset001_PancreasMultilabel"

CONFIG="3d_fullres_iso"
FOLD=0
TRAINER="nnUNetTrainer_1000epochs"
PLANS="nnUNetBaselinesPlans"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="hera"
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
