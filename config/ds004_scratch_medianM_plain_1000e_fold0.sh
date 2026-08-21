#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# DS004 FROM-SCRATCH baseline — ResEnc-M, MEDIAN (default) spacing, 1000 epochs.
#
# Deliberately the "no tricks" control for the ds004 family:
#   * NO pretrained weights (PRETRAINED_WEIGHTS empty -> random init, no -pretrained_weights)
#   * NO DA5 (plain nnU-Net default augmentation)
#   * nnU-Net stock schedule: 1000 epochs, initial_lr = 1e-2, PolyLR
#
# TRAINER = nnUNetTrainer — the stock trainer, nothing overridden. 1000 epochs,
# initial_lr = 1e-2, PolyLR (NOT the lin-warmup one) and default augmentation all come
# straight from nnUNetTrainer's own defaults (nnUNetTrainer.py:158,169,562-566).
#
# PLANS = ResEncMMedian is byte-identical to what stock
#   nnUNetv2_plan_experiment -d 4 -pl nnUNetPlannerResEncM
# produces (verified by diff 2026-08-13): same architecture, patch_size [64,160,224],
# batch_size 2, spacing, normalization. The ONLY difference is data_identifier, renamed
# to nnUNetPlans_3d_fullres_median so it points at the already-preprocessed folder
# instead of forcing a re-preprocess. Note the stock planner's target spacing IS the
# dataset median — "median" is nnU-Net's default; the ISO plans are the deviation.
#
# Counterpart of ds004_ft_medianM_plain_fold0.sh (same net, same plans, but finetuned
# from Dataset999 for 250e at lr 1e-3) — the pair isolates the value of the pretraining.
#
# TRAIN_NODE = zeus, and that is deliberate: zeus is the ONLY small node with a Turing
# card (RTX 2080 Ti, 10 GB). titan (TITAN X) and atenea (TITAN Xp) are both Pascal (CC 6.1,
# no tensor cores), so nnU-Net's AMP buys them nothing and the SAME plan measures
# 428-465 s/epoch there vs 127-133 s/epoch on zeus -- a ~3.5x tax. On Pascal, 1000 epochs
# (~120 h) would blow through the 96 h association MaxWall; on zeus it is ~36 h and fits
# in a single job, which is why this can be launched as step `all`.
# ResEnc-M patch 64x160x224 @ bs2 fits zeus's 10 GB (the same plan already trained there
# for the 250e finetunes). train.sh exports nnUNet_compile=0 globally.
# Inference stays on the Pascal nodes -- it is short and not the bottleneck, and it keeps
# zeus's GPUs free for training.
# ──────────────────────────────────────────────────────────────────────────────
EXPERIMENT_NAME="ds004_scratch_medianM_plain_1000e_fold0"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"

CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainer"
PLANS="ResEncMMedian"

PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_best.pth"

# ── Compute resources ─────────────────────────────────────────────────────────
TRAIN_NODE="zeus"
INFER_NODE="atenea"
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="12:00:00"
EVAL_TIME="02:00:00"
