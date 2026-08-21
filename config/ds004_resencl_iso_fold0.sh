#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 (cropped2) ResEnc-L, ISOTROPIC 1x1x1, from scratch, 1000 epochs.
# Plans ResEncLISO -> data nnUNetPlans_3d_fullres_iso (patch 112x256x256). 24 GB node.
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="ds004_resencl_iso_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer"
PLANS="ResEncLISO"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# This fold has no .mlflow_run_id (training predates the persistent-run-id
# mechanism), so evaluate must open a fresh MLflow run rather than append.
EVAL_FRESH_RUN=1

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"      # 24GB, full-3D DA (CPU-heavy) → dionisio has 64 cores; hera repointed 2026-08-18
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_CPUS=16              # full-3D DA is CPU-bound; feed the ~12 DA workers real cores
export nnUNet_n_proc_DA=16
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"

# TRAIN_NODE repointed hera -> dionisio 2026-08-18: hera still fails CUDA init
# (Error 804 / NVML driver-library version mismatch, smoke test job 164333) and this
# plan needs a 24 GB card, so dionisio is the only node that can hold it. Note this run
# ORIGINALLY trained on hera; MLflow keeps the true node in each run's `node` tag.
