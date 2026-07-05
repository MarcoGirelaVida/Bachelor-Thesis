#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 ResEnc-L + DA5 augmentation suite, ISOTROPIC 1x1x1, from scratch, 1000 epochs.
# Trainer nnUNetTrainerDA5. Plans ResEncLISO. 24 GB node.
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="ds004_resencl_iso_da5_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainerDA5"
PLANS="ResEncLISO"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="dionisio"      # policy: heaviest DA (DA5 + full-3D iso) on dionisio (best CPU, 64 cores)
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_CPUS=20              # DA5 + full-3D iso is the most CPU-hungry run → most cores + workers
export nnUNet_n_proc_DA=20
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
