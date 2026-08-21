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

VALID_STEPS="train infer evaluate infer_uncertainty infer_ensemble_uncertainty infer_evaluate all"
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
    local script_args=()  # optional arguments to pass to the script (e.g. input dirs for inference)
    local dep_args=()
    if [[ -n "${dependency}" ]]; then
        dep_args=(--dependency="${dependency}" --kill-on-invalid-dep=yes)
    fi

    local resource_args=()
    case "${step}" in
        train)
            # --cpus-per-task is critical: nnU-Net spawns ~12 DA worker processes per GPU
            # (get_allowed_n_proc_DA), but SLURM defaults to NumCPUs=2 → the GPU starves on
            # CPU-bound augmentation (worst for full-3D-DA / isotropic / DA5 runs). Give cores.
            resource_args=(
                --nodelist="${TRAIN_NODE}"
                --gres="gpu:${N_GPUS}"
                --cpus-per-task="${TRAIN_CPUS:-12}"
                --mem="${TRAIN_MEM}"
                --time="${TRAIN_TIME}"
            )
            ;;
        infer)
            # Check if the user has initialize the INPUT_TEST and INPUT_TRAIN variables with a custom input directory for inference, in which case we pass them as arguments. Otherwise, call it without arguments so infer.sh uses the default nnU-Net raw data structure.
            if [[ -n "${INPUT_TEST:-}" && -n "${INPUT_TRAIN:-}" ]]; then
                script_args=("${INPUT_TEST}" "${INPUT_TRAIN}")
            fi
            resource_args=(
                --nodelist="${INFER_NODE}"
                --gres="gpu:1"
                --cpus-per-task="${INFER_CPUS:-8}"
                --mem="${INFER_MEM}"
                --time="${INFER_TIME}"
            )
            ;;
        infer_uncertainty)
            resource_args=(
                --nodelist="${INFER_NODE}"
                --gres="gpu:1"
                --mem="${INFER_MEM}"
                --time="${INFER_TIME}"
            )
            ;;
        infer_ensemble_uncertainty)
            resource_args=(
                --nodelist="${INFER_NODE}"
                --gres="gpu:1"
                --cpus-per-task="${INFER_CPUS:-8}"
                --mem="${INFER_MEM}"
                --time="${INFER_TIME}"
            )
            ;;
        evaluate)
            # Evaluate is CPU-only — no GPU needed. Leave EVAL_NODE empty to let
            # SLURM place it on any free node (so it never waits on a GPU node).
            resource_args=(
                --mem="${EVAL_MEM}"
                --time="${EVAL_TIME}"
            )
            if [[ -n "${EVAL_NODE:-}" ]]; then
                resource_args+=(--nodelist="${EVAL_NODE}")
            fi
            ;;
    esac

    # Redirect temp to the shared filesystem. Some compute nodes (e.g. atenea)
    # have a full local /tmp, which makes pixi environment activation crash with
    # "No space left on device" before the job even starts. Pointing TMPDIR at the
    # (large) shared FS avoids depending on any node's /tmp.
    local shared_tmp="${PROJECT_ROOT}/experiments/tmp"
    mkdir -p "${shared_tmp}"

    local job_id
    job_id=$(sbatch \
        --parsable \
        "${resource_args[@]}" \
        "${dep_args[@]}" \
        --export=ALL,CONFIG_FILE="${CONFIG_FILE_ABS}",TMPDIR="${shared_tmp}" \
        --chdir="${PROJECT_ROOT}" \
        "${script}" "${script_args[@]}")

    echo "${job_id}"
}

# ── Submit step(s) ────────────────────────────────────────────────────────────
case "${STEP}" in
    train)
        # Optional DEP env var (e.g. DEP="afterany:123456") serializes this training
        # after another job — used to avoid running two DA-heavy trainings concurrently
        # on the same node (DA-worker starvation → 48h wall; see the CV-timeout lesson).
        JOB_ID=$(submit_job "train" "${DEP:-}")
        echo "[train]    → SLURM job ${JOB_ID}${DEP:+  (depends on ${DEP})}"
        ;;

    infer)
        JOB_ID=$(submit_job "infer" "")
        echo "[infer]    → SLURM job ${JOB_ID}"
        ;;

    evaluate)
        JOB_ID=$(submit_job "evaluate" "")
        echo "[evaluate] → SLURM job ${JOB_ID}"
        ;;

    infer_uncertainty)
        JOB_ID=$(submit_job "infer_uncertainty" "")
        echo "[infer_uncertainty] → SLURM job ${JOB_ID}"
        ;;

    infer_ensemble_uncertainty)
        JOB_ID=$(submit_job "infer_ensemble_uncertainty" "")
        echo "[infer_ensemble_uncertainty] → SLURM job ${JOB_ID}"
        ;;

    infer_evaluate)
        JOB_INFER=$(submit_job "infer" "")
        echo "[infer]    → SLURM job ${JOB_INFER}"

        JOB_EVAL=$(submit_job "evaluate" "afterok:${JOB_INFER}")
        echo "[evaluate] → SLURM job ${JOB_EVAL}  (depends on ${JOB_INFER})"

        echo ""
        echo "Inference + evaluation submitted (no training). Monitor with:"
        echo "  squeue -u \$(whoami)"
        ;;

    all)
        # Optional DEP env var (e.g. DEP="afterany:123456") serializes the training
        # step after another job — used to avoid two DA-heavy trainings running
        # concurrently on the same node (DA-worker starvation → 48h wall).
        JOB_TRAIN=$(submit_job "train" "${DEP:-}")
        echo "[train]    → SLURM job ${JOB_TRAIN}${DEP:+  (depends on ${DEP})}"

        JOB_INFER=$(submit_job "infer" "afterok:${JOB_TRAIN}")
        echo "[infer]    → SLURM job ${JOB_INFER}  (depends on ${JOB_TRAIN})"

        JOB_EVAL=$(submit_job "evaluate" "afterok:${JOB_INFER}")
        echo "[evaluate] → SLURM job ${JOB_EVAL}  (depends on ${JOB_INFER})"

        echo ""
        echo "All three jobs submitted. Monitor with:"
        echo "  squeue -u \$(whoami)"
        ;;
esac
