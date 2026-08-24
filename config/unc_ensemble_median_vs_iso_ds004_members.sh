#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# ENSEMBLE uncertainty, PER-MEMBER re-run (Phase 4).
#
# Same two 4-fold ensembles as unc_ensemble_median_vs_iso_ds004{,_perclass}.sh,
# but saves three things the earlier runs discarded, all needed by the Phase 4
# post-hoc analyses:
#
#   1. member_segs — each of the 8 folds' OWN argmax (uint8 [8,z,y,x], cropped).
#      The earlier runs kept only family means, so a "which of the 8 models is
#      right at this voxel" oracle was impossible; only Median-vs-ISO was. The
#      per-family oracle came out at just +0.022 mean fg Dice, and the per-member
#      version is the strictly richer ceiling that supersedes it.
#   2. entropy_iso / lc_iso — the ISO family's own consensus uncertainty. Only
#      `bald_iso` was stored before, and H(iso_mean) cannot be recovered from it,
#      which made a symmetric "pick the more confident family" rule uncomputable.
#   3. prob_tumor_median / prob_tumor_iso — family-specific tumour probability.
#      `prob_tumor` is the 8-member grand mean while the exported seg is the
#      Median-only argmax, so post-hoc re-thresholding mixed the two families.
#
# Writes to the "_members" output tag; the two validated earlier runs are
# untouched.
#
# Submit: bash scripts/launch.sh config/unc_ensemble_median_vs_iso_ds004_members.sh infer_ensemble_uncertainty
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME="unc_ensemble_median_vs_iso_ds004_members"

DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"
CONFIG="3d_fullres"
FOLD=0

MEDIAN_MODEL="nnUNetTrainer1e3_250e__ResEncLMedian__3d_fullres"
ISO_MODEL="nnUNetTrainer1e3_250e__ResEncLISO__3d_fullres"

ENS_FOLDS="0 1 2 3"
ENS_CHECKPOINT="checkpoint_final"
ENS_CROP_MARGIN=32
ENS_OUT_SUFFIX="_members"      # -> uncertainty_ensemble/..._checkpoint_final_members/test
ENS_SAVE_MEMBERS=1             # pass --save_members to predict_ensemble_uncertainty.py

TRAINER="nnUNetTrainer1e3_250e"
PLANS="ResEncLMedian"
PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_final.pth"

TRAIN_NODE="dionisio"
INFER_NODE="titan"     # atenea had <32G free; titan ran the identical _perclass job
EVAL_NODE=""

N_GPUS=1
TRAIN_MEM="48G"
INFER_MEM="32G"
EVAL_MEM="16G"

TRAIN_TIME="96:00:00"
INFER_TIME="08:00:00"
EVAL_TIME="02:00:00"
