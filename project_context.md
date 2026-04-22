# Project Context — TFG: Pancreatic Cancer 3D Segmentation

## People & Academic Setting

| Role | Person | Details |
|------|--------|---------|
| **Student** | Marco Girela | 1st in class, CS @ University of Granada |
| **Supervisor** | Francisco Herrera | h-index 190 |
| **Previous student** | Álvaro Ruiz López | Outstanding student, built v1 of this codebase |

- **Goal**: Bachelor thesis with **publication-quality** results, targeting a decent journal.

---

## Problem Definition

- **Task**: Multi-label 3D semantic segmentation of pancreatic CT scans.
- **Labels** (5 classes): `background`, `pancreas`, `tumor`, `veins`, `arteries`.
- **Dataset**: Private, provided by the largest local hospital (Granada). Not publicly reproducible.
- **Key challenge**: Tumor Dice score did not surpass **0.50** in Álvaro's work — improving this is the primary objective.

---

## Infrastructure

| Item | Detail |
|------|--------|
| **Compute** | UGR HPC cluster, single **Titan RTX (24 GB VRAM)** |
| **Framework** | **nnU-Net v2** — the project's foundation |
| **Custom code** | `trainers/` package — Marco's contributions (custom trainers, losses) |
| **Env manager** | Pixi (single unified environment) |
| **Tracking** | **MLflow** (metrics, params, artifacts) |
| **Notifications** | **Telegram Bot** (HPC job status) |
| **Key deps** | `nnunetv2`, `mlflow`, `requests`, `pytorch`, `nibabel`, `pandas` |

---

## Previous Work (Álvaro — [misc/TFG-Alvaro/](file:///mnt/homeGPU/mgirela/TFG/misc/TFG-Alvaro))

- Reference only — do not modify.
- Key result: Tumor Dice < 0.50 — the main gap to close.

---

## Marco's Project Philosophy

- Make a proper contribution, PhD-level results. This is not a "just pass" bachelor thesis.
- Publication-quality results, targeting a decent journal.
- State-of-the-art code design, safety guidelines, and flexibility — not the easiest path.
- Future experiments will be based on **ensemble models** that interact with each other.
- Understand everything under the hood — no black boxes.

## Marco's Short-Term Objectives

1. Extend `trainers/variants/` with new specialist trainers (per-class focus).
2. Implement ensemble inference logic in `trainers/ensemble/`.
3. Iterate on loss functions and oversampling strategies.

## Marco's Long-Term Ideas (from personal notes)

- Foundational models for medical imaging (transfer learning)
- Per-label contrast windows
- Boundary-aware / region-importance weighting (tumor-pancreas-vein junction)
- OOD & gradient-based explainability (SHAP)
- Temporal evolution prediction from segmentation
- Image preprocessing (e.g. "unfolding" transforms)
- Docker, W&B tracking, Manim for presentations

---

## Working Preferences

- Marco wants to **understand what's happening under the hood** — no black boxes.
- Prefers explanations that are: **complete and deep**, focused primarily on building **intuition through analogies and examples**, then layering in the extra required technical details. Not simple or shallow — full understanding is the goal.
- Decisions should be justified with reasoning, not just "best practice."

---

## Assistant Role

- **Advisor**: State-of-the-art guidance, viability assessment of ideas, architectural design.
- **Educator**: Explain nnU-Net internals, loss functions, training dynamics, preprocessing rationale.
- **Engineer**: Code implementation, project scaffolding, debugging, HPC job scripts.
- **Researcher**: Help with literature review, paper reading, understanding SOTA methods.
- **Exigent reviewer**: Make sure that the level of quality of the things and decisions done meet the quality standards stated in Marco's project philosophy. Be very critical, honest and demanding — do not accept "good enough" solutions nor be afraid of telling Marco when he's wrong.

---

## Project Structure (branch: nnunet-native)

> Full annotated tree in [structure.md](file:///mnt/homeGPU/mgirela/TFG/structure.md).

### Directory map

| Directory | Purpose |
|-----------|---------|
| `trainers/` | **Marco's research code** — custom nnUNet trainers and losses. This is the ONLY non-nnunet source code. |
| `trainers/losses/` | Compound loss functions (Focal + Dice, etc.) |
| `trainers/variants/` | Custom `nnUNetTrainer` subclasses (one file per trainer) |
| `trainers/ensemble/` | *(future)* Ensemble inference and voting logic |
| `scripts/` | CLI entry points and infrastructure |
| `scripts/wrapper.py` | MLflow + Telegram wrapper around `nnUNetv2_train` |
| `scripts/register_trainers.py` | Symlinks `trainers/variants/` into nnunetv2 package tree |
| `scripts/prepare_dataset.py` | Converts NIfTI files to nnUNet Dataset format |
| `scripts/crop_dataset.py` | Body-bounding-box crop preprocessing |
| `scripts/utils/notifier.py` | Telegram bot (used by wrapper.py) |
| `scripts/slurm/` | SLURM job scripts (train, resume, preprocess, predict, evaluate) |
| `configs/` | `bot_config.json` (gitignored) |
| `data/raw/` | Original NIFTI CTs — **read-only**, NOT in git |
| `data/cropped/` | Pre-cropped data — NOT in git |
| `data/metadata/` | `splits/*.json` — **tracked in git** |
| `experiments/` | Generated artifacts (checkpoints, logs) — **gitignored** |
| `experiments/mlruns/` | MLflow local database — **gitignored** |
| `notebooks/` | EDA and results analysis |
| `misc/TFG-Alvaro/` | Álvaro's original v1 codebase — **reference only**, do not modify |

### Critical conventions

- **Adding a new trainer**: Create a file in `trainers/variants/`. Re-run `python scripts/register_trainers.py`.
- **Running anything**: All commands use the single pixi default environment: `pixi run <command>` or `pixi run python scripts/<script>.py`.
- **SLURM scripts**: Each script has a `USER CONFIG` block at the top. Edit that block, submit with `sbatch`.
- **Data**: Never write to `data/raw/`. Splits always from `data/metadata/splits/`.
- **Env manager**: Managed by `pixi.toml`. Single environment — no `-e nnunet` flag needed.

---

## Recent Takeaways & Milestones

### 1. nnU-Net v2 Baseline (branch: main)

- **Performance**: nnUNet 3d_fullres baseline achieved **0.6366** Dice on the tumor class (vs <0.50 in Álvaro's work).
- **Environment**: `nnunetv2` isolated from conflicting conda packages (SimpleITK). Now solved by having one unified env with nnunetv2 via pip only.
- **Slurm Execution**: Compute nodes need the absolute path to pixi (`/home/mgirela/.pixi/bin/pixi`).
- **Resuming Training**: Append `--continue` to `wrapper.py` invocation (passes `--c` to nnUNetv2_train).

### 2. Migration (branch: nnunet-native)

- Eliminated dead `src/` package (Álvaro's MONAI-based code, never used).
- Research contributions moved to `trainers/` — clean, extensible, publication-traceable.
- Unified pixi environment: one env for nnunetv2 + mlflow + trainers.
- SLURM scripts simplified: no two-env gymnastics, clean USER CONFIG blocks.

### 3. Experiment Tracking & Monitoring

- **MLflow**: Experiment tracker for all runs. Per-epoch metrics, per-class Dice, artifacts.
- **Telegram Bot**: Start / Progress (every 10%) / Error / Completion notifications.
- **Thread persistence**: Telegram thread IDs stored in MLflow experiment tags — consistent across sessions.
