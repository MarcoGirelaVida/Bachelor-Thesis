#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 fine-tune from Dataset999 (ISO-pretrained ResEnc-L) — ISO, DA5, PolyLR+warmup.
# SAMPLING ABLATION: tumor-weighted foreground oversampling (W3).
# Identical to the winning recipe (ds004_ft_iso_da5_polylrlin_fold0) except the
# forced-fg class draw is biased toward tumor (label 2) 3x vs each other class, so
# tumor anchors ~50% of forced-fg patches instead of the uniform ~25%. Everything
# else (loss, lr, epochs, DA5, plans, pretrained weights) is held fixed, so any
# metric delta is attributable to the sampling. Baseline = ds004_ft_iso_da5_polylrlin.
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="ds004_ft_iso_da5_polylrlin_tumorFgW3_fold1"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=1
TRAINER="nnUNetTrainer1e3_250e_DA5_polylrlin_tumorFgW3"
PLANS="ResEncLISO"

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

# fold 1 generated 2026-08-18 from ds004_ft_iso_da5_polylrlin_tumorFgW3_fold0.sh: FOLD 0->1, TRAIN_NODE pinned to
# dionisio because hera still fails CUDA init (Error 804, NVML driver/library mismatch,
# verified by GPU smoke test job 164333) and the ResEnc-L patch does not fit the 10-11 GB nodes.
