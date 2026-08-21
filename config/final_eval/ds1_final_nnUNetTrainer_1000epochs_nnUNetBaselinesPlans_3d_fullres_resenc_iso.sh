#!/usr/bin/env bash
# Final-checkpoint infer+eval of an existing run. Separate _final predictions dir
# + fresh MLflow run (EVAL_FRESH_RUN=1) → never overwrites the best-checkpoint results.
EXPERIMENT_NAME="finaleval_nnUNetTrainer_1000epochs__nnUNetBaselinesPlans__3d_fullres_resenc_iso"
DATASET_ID=1
DATASET_NAME="Dataset001_PancreasMultilabel"
CONFIG="3d_fullres_resenc_iso"
FOLD=0
TRAINER="nnUNetTrainer_1000epochs"
PLANS="nnUNetBaselinesPlans"
PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_final.pth"
EVAL_FRESH_RUN=1
TRAIN_NODE="dionisio"; INFER_NODE="zeus"; EVAL_NODE=""
N_GPUS=1
TRAIN_MEM="48G"; INFER_MEM="64G"; EVAL_MEM="16G"
TRAIN_TIME="48:00:00"; INFER_TIME="12:00:00"; EVAL_TIME="02:00:00"
