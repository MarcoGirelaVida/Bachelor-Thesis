#!/bin/bash
#SBATCH --job-name=totalseg_bench
#SBATCH --output=experiments/nnunet/logs/totalseg_bench_%A.out
#SBATCH --error=experiments/nnunet/logs/totalseg_bench_%A.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=dios
#SBATCH --nodes=1

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
PIXI="${PROJECT_ROOT}/bin/pixi"

echo "Project root : ${PROJECT_ROOT}"
echo "Job started  : $(date)"

${PIXI} run python ${PROJECT_ROOT}/experiments/totalseg/run_benchmark.py

echo "Job finished : $(date)"
