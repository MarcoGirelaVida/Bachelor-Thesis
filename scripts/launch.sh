#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# launch.sh — Single entry point for the train → infer → evaluate pipeline.
#
# Usage:
#   bash scripts/launch.sh CONFIG_FILE STEP
#
# Arguments:
#   CONFIG_FILE   Path to an experiment config (e.g. config/experiments/baseline_fold0.sh)
#   STEP          train | infer | evaluate | all
#
# Examples:
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh train
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh infer
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh evaluate
#   bash scripts/launch.sh config/experiments/baseline_fold0.sh all
#
# The "all" step chains the three jobs with SLURM dependencies so they run
# automatically in sequence: train → infer (after train) → evaluate (after infer).
# ──────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Argument validation ───────────────────────────────────────────────────────
CONFIG_FILE="${1:-}"
STEP="${2:-}"

if [[ -z "${CONFIG_FILE}" || -z "${STEP}" ]]; then
    echo "Usage: bash scripts/launch.sh CONFIG_FILE STEP"
    echo "  CONFIG_FILE   e.g. config/experiments/baseline_fold0.sh"
    echo "  STEP          train | infer | evaluate | all"
    exit 1
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "[ERROR] Config file not found: ${CONFIG_FILE}"
    exit 1
fi

VALID_STEPS="train infer evaluate all"
if [[ ! " ${VALID_STEPS} " =~ " ${STEP} " ]]; then
    echo "[ERROR] Unknown step: '${STEP}'. Must be one of: ${VALID_STEPS}"
    exit 1
fi

# ── Locate project root (directory of this script's parent) ──────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Export nnUNet paths so config files can reference ${nnUNet_results}, etc.
export nnUNet_raw="${PROJECT_ROOT}/experiments/nnunet/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/experiments/nnunet/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/experiments/nnunet/nnUNet_results"

# ── Load config ───────────────────────────────────────────────────────────────
# shellcheck source=/dev/null
source "${CONFIG_FILE}"

# Resolve absolute path for config file (so SLURM job can find it from any cwd)
CONFIG_FILE_ABS="$(cd "$(dirname "${CONFIG_FILE}")" && pwd)/$(basename "${CONFIG_FILE}")"

echo "============================================================"
echo " Pipeline launcher"
echo " Config    : ${CONFIG_FILE}"
echo " Experiment: ${EXPERIMENT_NAME}"
echo " Step      : ${STEP}"
echo "============================================================"

# ── Helper: submit one SLURM job ─────────────────────────────────────────────
# Returns the job ID via stdout.
submit_job() {
    local step="$1"
    local dependency="$2"   # "" for no dependency, "afterok:JOBID" otherwise
    local script="${PROJECT_ROOT}/scripts/slurm/${step}.sh"

    local dep_args=()
    if [[ -n "${dependency}" ]]; then
        dep_args=(--dependency="${dependency}" --kill-on-invalid-dep=yes)
    fi

    local resource_args=()
    case "${step}" in
        train)
            resource_args=(
                --nodelist="${TRAIN_NODE}"
                --gres="gpu:${N_GPUS}"
                --mem="${TRAIN_MEM}"
                --time="${TRAIN_TIME}"
            )
            ;;
        infer)
            resource_args=(
                --nodelist="${INFER_NODE}"
                --gres="gpu:1"
                --mem="${INFER_MEM}"
                --time="${INFER_TIME}"
            )
            ;;
        evaluate)
            resource_args=(
                --nodelist="${EVAL_NODE}"
                --mem="${EVAL_MEM}"
                --time="${EVAL_TIME}"
            )
            ;;
    esac

    local job_id
    job_id=$(sbatch \
        --parsable \
        "${resource_args[@]}" \
        "${dep_args[@]}" \
        --export=ALL,CONFIG_FILE="${CONFIG_FILE_ABS}" \
        --chdir="${PROJECT_ROOT}" \
        "${script}")

    echo "${job_id}"
}

# ── Submit step(s) ────────────────────────────────────────────────────────────
case "${STEP}" in
    train)
        JOB_ID=$(submit_job "train" "")
        echo "[train]    → SLURM job ${JOB_ID}"
        ;;

    infer)
        JOB_ID=$(submit_job "infer" "")
        echo "[infer]    → SLURM job ${JOB_ID}"
        ;;

    evaluate)
        JOB_ID=$(submit_job "evaluate" "")
        echo "[evaluate] → SLURM job ${JOB_ID}"
        ;;

    all)
        JOB_TRAIN=$(submit_job "train" "")
        echo "[train]    → SLURM job ${JOB_TRAIN}"

        JOB_INFER=$(submit_job "infer" "afterok:${JOB_TRAIN}")
        echo "[infer]    → SLURM job ${JOB_INFER}  (depends on ${JOB_TRAIN})"

        JOB_EVAL=$(submit_job "evaluate" "afterok:${JOB_INFER}")
        echo "[evaluate] → SLURM job ${JOB_EVAL}  (depends on ${JOB_INFER})"

        echo ""
        echo "All three jobs submitted. Monitor with:"
        echo "  squeue -u \$(whoami)"
        ;;
esac
