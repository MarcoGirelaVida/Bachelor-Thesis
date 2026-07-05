#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# Average nnU-Net: default PlainConvUNet, DEFAULT 8 GB gpu_memory_target (no re-plan),
# MEDIAN spacing, 1000 epochs (base nnUNetTrainer). Plans testPlainConv reuses the
# already-preprocessed median data (data_identifier -> nnUNetPlans_3d_fullres_median).
# Fits an 8 GB card -> runs on a small node (titan).
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="avg_plainconv_median_ds001_fold0"

DATASET_ID=1
DATASET_NAME="Dataset001_PancreasMultilabel"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer"
PLANS="testPlainConv"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="zeus"          # policy: 8GB pseudo-2D plainconv on zeus, keep 24GB nodes for ResEnc
INFER_NODE="atenea"        # inference on the shitty nodes only
EVAL_NODE=""

N_GPUS=1
TRAIN_CPUS=8               # pseudo-2D DA is light; 8 cores is plenty
TRAIN_MEM="40G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="72:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"

# TITAN X (Pascal, CC 6.1) cannot run Triton/torch.compile → disable it (these 8GB jobs may land on titan).
export nnUNet_compile=f
