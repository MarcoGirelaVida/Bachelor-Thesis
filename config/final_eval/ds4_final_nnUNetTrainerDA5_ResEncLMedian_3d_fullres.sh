#!/usr/bin/env bash
# Final-checkpoint infer+eval of an existing run. Separate _final predictions dir
# + fresh MLflow run (EVAL_FRESH_RUN=1) → never overwrites the best-checkpoint results.
EXPERIMENT_NAME="finaleval_nnUNetTrainerDA5__ResEncLMedian__3d_fullres"
DATASET_ID=4
DATASET_NAME="Dataset004_PancreasMultilabelCropped2"
CONFIG="3d_fullres"
FOLD=0
TRAINER="nnUNetTrainerDA5"
PLANS="ResEncLMedian"
PRETRAINED_WEIGHTS=""
CHECKPOINT="checkpoint_final.pth"
EVAL_FRESH_RUN=1
TRAIN_NODE="dionisio"; INFER_NODE="atenea"; EVAL_NODE=""
N_GPUS=1
TRAIN_MEM="48G"; INFER_MEM="32G"; EVAL_MEM="16G"
TRAIN_TIME="48:00:00"; INFER_TIME="12:00:00"; EVAL_TIME="02:00:00"
