#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 fine-tune from Dataset999 (ISO-pretrained ResEnc-L) — Median, no DA5, PolyLR+warmup
# 250 epochs, lr=1e-3, pretrained weights loaded (partial warn+skip for ISO's
# 7th stage; full 6->6 match for Median). Default infer+eval on ds004 imagesTs.
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="ds004_ft_median_plain_polylrlin_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer1e3_250e_polylrlin"
PLANS="ResEncLMedian"

PRETRAINED_WEIGHTS="${nnUNet_results}/Dataset999_PancCTPretrain/nnUNetTrainer1e3__nnUNetResEncUNetLPlans__3d_fullres_bs4/fold_all/checkpoint_best.pth"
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

# TRAIN_NODE repointed hera -> dionisio 2026-08-18: hera still fails CUDA init
# (Error 804 / NVML driver-library version mismatch, smoke test job 164333) and this
# plan needs a 24 GB card, so dionisio is the only node that can hold it. Note this run
# ORIGINALLY trained on hera; MLflow keeps the true node in each run's `node` tag.
