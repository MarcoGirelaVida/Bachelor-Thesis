# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Bachelor's thesis (TFG) on **3D segmentation of pancreatic ductal adenocarcinoma** for the
**PANTHER Challenge**. It is a fork of MIC-DKFZ's nnU-Net v2 (the `nnunetv2/` package is the
vendored, lightly customized upstream) with a **config-file-driven experiment pipeline** layered
on top in `scripts/`, `config/`, and `panther_utilities/`. Segmentation classes:
`1=pancreas, 2=tumor, 3=veins, 4=arteries`.

Runs on an HPC SLURM cluster. Environments are managed with **pixi** (a bundled binary lives at
`bin/pixi`); Python is pinned to 3.10 and CUDA to 12.1.

## Common commands

```bash
# Full pipeline for one experiment (train → infer → evaluate, chained by SLURM deps)
bash scripts/launch.sh config/baseline_classic_ds001_fold0.sh all

# Individual steps
bash scripts/launch.sh <config-file> train            # submit training
bash scripts/launch.sh <config-file> infer            # inference on test + train sets
bash scripts/launch.sh <config-file> evaluate         # metrics + MLflow upload (CPU-only)
bash scripts/launch.sh <config-file> infer_evaluate   # infer then evaluate (no training)
bash scripts/launch.sh <config-file> infer_uncertainty  # MC/TTA uncertainty inference

# Monitor SLURM jobs
squeue -u $(whoami)
tail -f experiments/nnunet/logs/train_<jobid>.out     # (and .err)

# Lint / format (dev env)
bin/pixi run -e dev ruff check .
bin/pixi run -e dev black .

# Run any script/tool inside the env (repo must be first on PYTHONPATH — see below)
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
bin/pixi run python scripts/<script>.py
bin/pixi run nnUNetv2_train ...

# Launch MLflow UI locally after pulling artifacts from HPC
./sync_hpc.sh mlflow

# Sync code + MLflow artifacts between local machine and HPC (run from local)
./sync_hpc.sh {pull|push}

# Preprocess a dataset (read-only SBATCH templates; submit directly with sbatch)
sbatch scripts/slurm/preprocess_median_ds001.sh      # or preprocess_iso_ds001.sh, etc.
```

## Environment & running things

Never rely on a globally-installed `nnunetv2`. Always run through pixi **and** put the repo first
on `PYTHONPATH` so the project's customized `nnunetv2/` wins over the installed package (the
installed one returns torch.Tensors from the dataloader, which breaks the old batchgenerators
transforms):

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
bin/pixi run <command>          # e.g. bin/pixi run nnUNetv2_train ...
bin/pixi run python scripts/...
bin/pixi shell                  # interactive
```

Lint/format (dev feature): `bin/pixi run -e dev ruff check .` and `bin/pixi run -e dev black .`.

## The experiment pipeline (primary workflow)

Everything flows through **one launcher and one config file per experiment**:

```bash
bash scripts/launch.sh <config-file> <step>
# step ∈ { train | infer | evaluate | infer_uncertainty | infer_evaluate | all }
```

- `config/*.sh` — **the only files you normally edit.** Each is a bash file defining an experiment:
  `EXPERIMENT_NAME`, `DATASET_ID/NAME`, `CONFIG` (e.g. `3d_fullres`), `FOLD`, `TRAINER`, `PLANS`,
  `PRETRAINED_WEIGHTS`, `CHECKPOINT`, and SLURM resources (`TRAIN_NODE`, `INFER_NODE`, `*_MEM`,
  `*_TIME`, `N_GPUS`). Read the header comment of each config — it documents the exact recipe.
- `scripts/slurm/*.sh` — **read-only SBATCH templates** (`train.sh`, `infer.sh`, `evaluate.sh`,
  `infer_uncertainty.sh`, `preprocess*.sh`). Do not edit these to configure a run; edit the config.
- `launch.sh` sets the nnU-Net env vars, sources the config, and `sbatch`es the template with the
  right resources. `all` / `infer_evaluate` chain jobs with `--dependency=afterok:` so they run in
  sequence. It also redirects `TMPDIR` to `experiments/tmp` (some nodes have a full local `/tmp`
  that crashes pixi activation).

`train.sh` resume logic: if a `checkpoint_latest/final.pth` exists it resumes with `--c` (and
**ignores** `PRETRAINED_WEIGHTS` — the two are mutually exclusive in nnU-Net); otherwise it starts
fresh with `-pretrained_weights`.

## nnU-Net paths & datasets

The launcher/templates export nnU-Net's env vars to repo-local dirs:

```
experiments/nnunet/nnUNet_raw
experiments/nnunet/nnUNet_preprocessed
experiments/nnunet/nnUNet_results
```

Datasets live under those (e.g. `Dataset001_PancreasMultilabel` plain/uncropped, `Dataset002_*`
cropped, `Dataset003_*`). Note two image-naming conventions: `data/raw/` uses `rtumXXX.nii.gz`
(no channel suffix), while `nnUNetv2_predict` needs `rtumXXX_0000.nii.gz` — `infer.sh` bridges this
with temporary symlink staging dirs that it cleans up afterward.

## Cross-validation splits (important)

nnU-Net's default random 80:20 split is **not** used. Stratified folds live in
`data/metadata/splits/kfold_cv.json` (4 folds; fold 0 = 66 train / 22 val). Before training,
`train.sh` runs `scripts/setup_splits.py` to write **all** folds into `splits_final.json` in the
preprocessed dir. Writing only one fold silently breaks `FOLD != 0` (nnU-Net falls back to a
leaked random split) — several early runs were affected; keep writing all folds. `setup_splits.py`
also hard-fails if any case in the fold is missing from the dataset's `imagesTr`.

## MLflow

Tracking is a **file store** at `experiments/mlruns` (`MLFLOW_TRACKING_URI=file://.../experiments/mlruns`);
experiment name = dataset name. There is **one canonical run schema** (params vs metrics vs tags)
defined in `scripts/mlflow_run_meta.py` and shared by three producers so they never drift:

- `nnunetv2/training/logging/mlflow_mixin.py` — live training curves. Called from `nnUNetTrainer`
  lifecycle hooks; persists the run id in `<fold_dir>/.mlflow_run_id` so requeued SLURM jobs resume
  the *same* run. All calls are `local_rank == 0`-guarded for DDP.
- `scripts/evaluate_and_upload.py` — post-training evaluation across subsets, uploaded to the same
  run. **Only `test_*` and `trainval_*` are unbiased**; `trainset_*` includes trained-on cases —
  never report those as generalisation.
- `scripts/rebuild_mlflow_runs.py` — reconstructs runs from disk artifacts.

## Custom nnU-Net extensions

Upstream is modified only additively. Custom trainer variants live under
`nnunetv2/training/nnUNetTrainer/variants/` (`data_augmentation/` DA5 & Ord0 resampling,
`training_length/` X-epoch trainers, plus `loss/`, `lr_schedule/`, `optimizer/`,
`network_architecture/`, `sampling/`). Consolidated experiment plans (`nnUNetBaselinesPlans`, etc.)
use inheritance to reduce redundancy — see the config header comments and the two classic re-plan
recipes (24 GB `gpu_memory_target` re-plan vs isotropic re-plan).

## Other tooling

- `panther_utilities/` — dataset/label converters (MSD/PANORAMA/PANTHER formats, mha→nifti) and the
  official challenge evaluators (`evaluate_local*.py`).
- `scripts/analysis/` + `notebooks/00–03_*.ipynb` — per-case analysis, error heatmaps, cross-run
  comparison, thesis figures (`scripts/generate_thesis_figures.py`).
- `scripts/predict_with_uncertainty.py` — MC/TTA uncertainty inference (`infer_uncertainty` step).
- `sync_hpc.sh {pull|push|mlflow}` — rsync code + MLflow artifacts between local machine and HPC
  (run from local; respects `.sync_exclude`).
- `panther-docs/` — upstream nnU-Net documentation (plans files, ResEnc presets, normalization,
  manual splits, region-based training, etc.).
- `docs/latex/` — the thesis manuscript.
