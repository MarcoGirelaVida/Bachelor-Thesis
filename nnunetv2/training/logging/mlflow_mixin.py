"""
MLflow integration for nnU-Net v2.

This module is imported by nnUNetTrainer and called from its lifecycle hooks
(on_train_start, on_epoch_end, on_train_end). No upstream logic is changed —
only new calls are inserted at the end of each hook.

Configuration via environment variables (set in the SLURM script USER CONFIG block):

    MLFLOW_TRACKING_URI      Path/URI to the MLflow tracking server.
                             Default: file://<project_root>/experiments/mlruns
    MLFLOW_EXPERIMENT        Experiment name. Default: dataset name (e.g. Dataset002_...)
    MLFLOW_RUN_NAME          Human-readable run name. Default: TrainerClass__fold_N
    MLFLOW_PRETRAINED_WEIGHTS Path to the pretrained weights file (for metadata only).
    MLFLOW_TAGS              JSON dict of additional tags, e.g. '{"note": "ablation-1"}'

Resume behaviour
----------------
When a SLURM job is killed and requeued, nnUNet resumes from checkpoint. MLflow
must resume the *same* run so that metrics appear as a continuous series. The
run_id is persisted in a plain-text sidecar file:

    <output_folder>/.mlflow_run_id

on_train_start:
  - file exists  → resume existing run (mlflow.start_run(run_id=...))
  - file missing → create new run, write run_id to file

DDP / multi-GPU safety
----------------------
Every MLflow call is guarded by `if local_rank == 0`. Only the rank-0 process
communicates with the tracking server.
"""

import json
import os
import socket
from pathlib import Path
from typing import TYPE_CHECKING, List

import numpy as np

if TYPE_CHECKING:
    # Only imported for type hints — avoids circular imports at runtime
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# ── Soft dependency: MLflow is optional ──────────────────────────────────────
_MLFLOW_AVAILABLE = False
try:
    import mlflow
    _MLFLOW_AVAILABLE = True
except ImportError:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_id_file(trainer: "nnUNetTrainer") -> Path:
    return Path(trainer.output_folder) / ".mlflow_run_id"


def _class_names(trainer: "nnUNetTrainer") -> List[str]:
    """Return foreground class names in label-index order (background excluded)."""
    labels: dict = trainer.dataset_json.get("labels", {})
    int_to_name = {v: k for k, v in labels.items() if isinstance(v, int)}
    sorted_ids = sorted(int_to_name.keys())
    return [int_to_name[i] for i in sorted_ids if i != 0]


# ─────────────────────────────────────────────────────────────────────────────
# Lifecycle hooks — called directly from nnUNetTrainer
# ─────────────────────────────────────────────────────────────────────────────

def mlflow_on_train_start(trainer: "nnUNetTrainer") -> None:
    """
    Start (or resume) an MLflow run. Called at the end of nnUNetTrainer.on_train_start().
    Sets trainer._mlflow_active = True/False so downstream hooks know whether to fire.
    """
    if trainer.local_rank != 0:
        trainer._mlflow_active = False
        return

    if not _MLFLOW_AVAILABLE:
        trainer.print_to_log_file(
            "[MLflow] mlflow package not installed — skipping experiment tracking. "
            "Run `pixi add mlflow` to enable it."
        )
        trainer._mlflow_active = False
        return

    # ── Resolve configuration from env-vars ──────────────────────────────────
    # Fall back to a path two levels above output_folder_base (which is
    # <nnUNet_results>/<dataset>/<trainer>__<plans>__<config>)
    default_uri = f"file://{Path(trainer.output_folder_base).parents[1] / 'mlruns'}"
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", default_uri)
    experiment_name = os.environ.get(
        "MLFLOW_EXPERIMENT", trainer.plans_manager.dataset_name
    )
    run_name = os.environ.get(
        "MLFLOW_RUN_NAME",
        f"{trainer.__class__.__name__}__fold{trainer.fold}"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    # ── Resume or create run ──────────────────────────────────────────────────
    rid_file = _run_id_file(trainer)
    existing_run_id = None
    if rid_file.exists():
        existing_run_id = rid_file.read_text().strip()
        trainer.print_to_log_file(
            f"[MLflow] Resuming existing run: {existing_run_id}"
        )

    tags = {
        "trainer":    trainer.__class__.__name__,
        "dataset":    trainer.plans_manager.dataset_name,
        "fold":       str(trainer.fold),
        "config":     trainer.configuration_name,
        "plans":      trainer.plans_manager.plans_name,
        "node":       socket.gethostname(),
        "slurm_job":  os.environ.get("SLURM_JOB_ID", "local"),
    }
    extra = os.environ.get("MLFLOW_TAGS", "{}")
    try:
        tags.update(json.loads(extra))
    except json.JSONDecodeError:
        trainer.print_to_log_file(
            f"[MLflow] WARNING: MLFLOW_TAGS is not valid JSON and will be ignored: {extra}"
        )

    run = mlflow.start_run(run_id=existing_run_id, run_name=run_name, tags=tags)
    trainer._mlflow_active = True

    # Persist run_id for future SLURM resumptions
    rid_file.parent.mkdir(parents=True, exist_ok=True)
    rid_file.write_text(run.info.run_id)
    trainer.print_to_log_file(
        f"[MLflow] Tracking URI : {tracking_uri}\n"
        f"[MLflow] Experiment   : {experiment_name}\n"
        f"[MLflow] Run name     : {run_name}\n"
        f"[MLflow] Run ID       : {run.info.run_id}"
    )

    # ── Log hyperparameters (only on first start, not on resume) ─────────────
    if trainer.current_epoch == 0:
        params = {
            # ── Trainer ──────────────────────────────────────────────────────
            "trainer_class":                 trainer.__class__.__name__,
            "dataset":                       trainer.plans_manager.dataset_name,
            "fold":                          trainer.fold,
            "configuration":                 trainer.configuration_name,
            "plans":                         trainer.plans_manager.plans_name,
            "num_epochs":                    trainer.num_epochs,
            "initial_lr":                    trainer.initial_lr,
            "weight_decay":                  trainer.weight_decay,
            "num_iterations_per_epoch":      trainer.num_iterations_per_epoch,
            "num_val_iterations_per_epoch":  trainer.num_val_iterations_per_epoch,
            "oversample_foreground_percent": trainer.oversample_foreground_percent,
            "pretrained_weights":            os.environ.get("MLFLOW_PRETRAINED_WEIGHTS", "none"),
        }

        # ── Configuration / Plans ─────────────────────────────────────────────
        cfg = trainer.configuration_manager
        if hasattr(cfg, "patch_size"):
            params["patch_size"] = str(list(cfg.patch_size))
        if hasattr(cfg, "batch_size"):
            params["batch_size"] = cfg.batch_size
        if hasattr(cfg, "spacing"):
            params["spacing"] = str([round(float(s), 4) for s in cfg.spacing])
        if hasattr(cfg, "batch_dice"):
            params["batch_dice"] = cfg.batch_dice
        if hasattr(cfg, "network_arch_class_name"):
            params["network_arch_class_name"] = cfg.network_arch_class_name
        if hasattr(cfg, "data_identifier"):
            params["data_identifier"] = cfg.data_identifier
        if hasattr(cfg, "pool_op_kernel_sizes") and cfg.pool_op_kernel_sizes:
            params["n_pooling_stages"] = len(cfg.pool_op_kernel_sizes)
            params["pool_op_kernel_sizes"] = str(cfg.pool_op_kernel_sizes)
        if hasattr(cfg, "n_conv_per_stage_encoder"):
            params["n_conv_per_stage_encoder"] = str(list(cfg.n_conv_per_stage_encoder))
        if hasattr(cfg, "n_conv_per_stage_decoder"):
            params["n_conv_per_stage_decoder"] = str(list(cfg.n_conv_per_stage_decoder))
        if hasattr(cfg, "use_mask_for_norm") and cfg.use_mask_for_norm is not None:
            params["use_mask_for_norm"] = str(list(cfg.use_mask_for_norm))

        # ── Dataset metadata ──────────────────────────────────────────────────
        dj = trainer.dataset_json
        params["num_training_cases"] = dj.get("numTraining", "?")
        params["file_ending"]        = dj.get("file_ending", "?")
        params["labels"]             = str(list(dj.get("labels", {}).keys()))
        if "channel_names" in dj:
            params["modality"] = str(dj["channel_names"])
        elif "modality" in dj:
            params["modality"] = str(dj["modality"])

        # ── GPU info ──────────────────────────────────────────────────────────
        try:
            import torch
            if torch.cuda.is_available():
                params["gpu"]          = torch.cuda.get_device_name(0)
                params["vram_gb"]      = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        except Exception:
            pass

        mlflow.log_params(params)


def mlflow_on_epoch_end(trainer: "nnUNetTrainer") -> None:
    """
    Log per-epoch scalars to MLflow. Called at the BEGINNING of
    nnUNetTrainer.on_epoch_end() so that self.current_epoch is still the
    just-completed epoch (super().on_epoch_end() increments it at the end).
    """
    if not getattr(trainer, "_mlflow_active", False):
        return

    epoch = trainer.current_epoch
    # v2.8.1: trainer.logger is a MetaLogger wrapper; the per-epoch dict now
    # lives on its inner LocalLogger (was directly on the logger in <=v2.6.4).
    log = trainer.logger.local_logger.my_fantastic_logging

    metrics: dict = {
        "train_loss":    float(np.round(log["train_losses"][-1], 6)),
        "val_loss":      float(np.round(log["val_losses"][-1], 6)),
        "mean_fg_dice":  float(np.round(log["mean_fg_dice"][-1], 6)),
        "ema_fg_dice":   float(np.round(log["ema_fg_dice"][-1], 6)),
        "lr":            float(log["lrs"][-1]),
    }

    # Per-class Dice scores
    class_names = _class_names(trainer)
    dice_per_class = log["dice_per_class_or_region"][-1]
    for i, dice in enumerate(dice_per_class):
        name = class_names[i] if i < len(class_names) else f"class_{i}"
        metrics[f"dice_{name}"] = float(np.round(dice, 6))

    # Epoch wall-clock duration (useful for spotting cluster contention)
    ts_end = log["epoch_end_timestamps"]
    ts_start = log["epoch_start_timestamps"]
    if ts_end and ts_start:
        metrics["epoch_duration_s"] = float(np.round(ts_end[-1] - ts_start[-1], 2))

    mlflow.log_metrics(metrics, step=epoch)


def mlflow_on_train_end(trainer: "nnUNetTrainer") -> None:
    """
    Upload final artifacts and close the MLflow run. Called at the end of
    nnUNetTrainer.on_train_end().
    """
    if not getattr(trainer, "_mlflow_active", False):
        return

    # progress.png — training curve generated by nnUNetLogger every epoch
    progress_png = Path(trainer.output_folder) / "progress.png"
    if progress_png.exists():
        mlflow.log_artifact(str(progress_png))

    # plans.json and dataset.json are written to output_folder_base by on_train_start
    for fname in ("plans.json", "dataset.json"):
        p = Path(trainer.output_folder_base) / fname
        if p.exists():
            mlflow.log_artifact(str(p))

    mlflow.end_run()
    trainer.print_to_log_file("[MLflow] Run ended and artifacts uploaded.")
