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
| **Framework** | MONAI / PyTorch |
| **Env manager** | Pixi (conda-forge) |
| **Key deps** | `monai >=1.5`, `pydantic >=2.12`, torch, SimpleITK, nibabel, albumentations, torchio |

---

## Previous Work (Álvaro — [misc/TFG-Alvaro/](file:///home/marco/Repos/TFG/misc/TFG-Alvaro))

### Code structure
- `src/data/`: datasets (2D & 3D), preprocessing, augmentation, transforms, splits
- `src/models/`: `standard_unet`, `unet3d`, `custom_deeplabv3`
- `src/losses/`: Dice, Focal, Combined loss
- `src/metrics/`: segmentation metrics (including MONAI-based)
- `src/training/`: Trainer, callbacks, scheduler, factory-based setup
- `src/evaluation/`, `src/inference/`, `src/utils/`
- [configs/](file:///home/marco/Repos/TFG/misc/TFG-Alvaro/configs): YAML-driven experiments, data configs, evaluation configs
- `slurm/`: HPC job scripts
- Report: [memoria-2.pdf](file:///home/marco/Repos/TFG/misc/TFG-Alvaro/memoria-2.pdf)

### Key results
- Multi-label segmentation with a single generalist model
- Tumor Dice < 0.50 — the main gap to close

---

## Marco's Short-Term Objectives

1. **Get familiarized** with Álvaro's codebase and preprocessing pipeline.
2. **Build clean project structure** for the new iteration.
3. **Model Ensemble** — train one specialized model per label (instead of a single generalist) and combine predictions. This is the first concrete idea to implement.

## Marco's Long-Term Ideas (from personal notes)

- Foundational models for medical imaging (transfer learning)
- Per-label contrast windows
- Boundary-aware / region-importance weighting (tumor-pancreas-vein junction)
- OOD & gradient-based explainability (SHAP)
- Temporal evolution prediction from segmentation
- Image preprocessing (e.g. "unfolding" transforms)
- MLflow, Docker, W&B/Tensorboard tracking, Manim for presentations

---

## Working Preferences

- Marco wants to **understand what's happening under the hood** — no black boxes.
- Prefers explanations that are: **complete and deep**, focused primarily on building **intuition through analogies and examples**, then layering in the extra required technical details. Not simple or shallow — full understanding is the goal.
- Decisions should be justified with reasoning, not just "best practice."

---

## Assistant Role

- **Advisor**: State-of-the-art guidance, viability assessment of ideas, architectural design.
- **Educator**: Explain MONAI internals, loss functions, training dynamics, preprocessing rationale.
- **Engineer**: Code implementation, project scaffolding, debugging, HPC job scripts.
