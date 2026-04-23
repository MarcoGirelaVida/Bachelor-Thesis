"""
tracking/artifacts.py
=====================
Collect and log nnUNet output artifacts + final validation metrics to MLflow.

Called once after ``nnUNetv2_train`` exits. Separated from the poller so that
artifact logging happens exactly once (post-training), not on every poll cycle.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from mlflow.entities import Metric

log = logging.getLogger(__name__)

# Standard files produced by every nnUNet run.
_CHECKPOINT_ARTIFACTS = [
    "checkpoint_best.pth",
    "checkpoint_final.pth",
    "plans.json",
    "dataset.json",
    "debug.json",
    "progress.png",
]


def log_training_artifacts(run_id: str, output_folder: Path) -> None:
    """
    Log all standard nnUNet output artifacts to MLflow.

    Includes checkpoints, plans, and every timestamped training log file
    (nnUNet creates a new ``training_log_<timestamp>.txt`` on each restart).

    Parameters
    ----------
    run_id : str
        Active MLflow run ID.
    output_folder : Path
        nnUNet fold output folder.
    """
    from mlflow import MlflowClient
    client = MlflowClient()

    for name in _CHECKPOINT_ARTIFACTS:
        _log_artifact_safe(client, run_id, output_folder / name)

    # All timestamped training logs (one per job submission / resume).
    for log_file in sorted(output_folder.glob("training_log*.txt")):
        _log_artifact_safe(client, run_id, log_file)


def log_validation_summary(run_id: str, output_folder: Path) -> None:
    """
    Parse ``validation/summary.json`` and log final Dice + HD95 per class.

    This file is written by ``nnUNetv2_train`` after the final validation
    pass at the end of training. It contains the most reliable metrics
    (computed on the full validation set, not pseudo-Dice on patches).

    Parameters
    ----------
    run_id : str
        Active MLflow run ID.
    output_folder : Path
        nnUNet fold output folder.
    """
    summary_path = output_folder / "validation" / "summary.json"
    if not summary_path.exists():
        log.info("No validation/summary.json found (training may not have completed).")
        return

    try:
        summary = json.loads(summary_path.read_bytes())
    except (json.JSONDecodeError, OSError) as exc:
        log.warning(f"Could not read validation summary: {exc}")
        return

    from mlflow import MlflowClient
    from mlflow.entities import Metric as MLMetric

    client = MlflowClient()
    ts = int(time.time() * 1000)

    try:
        client.log_artifact(run_id, str(summary_path), artifact_path="validation")
    except Exception as exc:
        log.warning(f"Could not upload summary.json: {exc}")

    from tracking.config import CLASS_NAMES
    class_means: dict = summary.get("mean", {})
    batch: list[Metric] = []
    for cls_id, vals in class_means.items():
        try:
            cls_name = CLASS_NAMES.get(int(cls_id), f"class_{cls_id}")
        except ValueError:
            cls_name = f"class_{cls_id}"
            
        dice = vals.get("Dice", float("nan"))
        hd95 = vals.get("HD95",  float("nan"))
        batch += [
            MLMetric(key=f"final_val_dice_{cls_name}", value=dice, timestamp=ts, step=0),
            MLMetric(key=f"final_val_hd95_{cls_name}", value=hd95, timestamp=ts, step=0),
        ]

    if batch:
        try:
            client.log_batch(run_id, metrics=batch)
            log.info(f"Logged final validation metrics for {len(class_means)} classes.")
        except Exception as exc:
            log.warning(f"Could not log final validation metrics: {exc}")


# ── Internal helper ────────────────────────────────────────────────────────────

def _log_artifact_safe(client, run_id: str, path: Path) -> None:
    if not path.exists():
        return
    try:
        client.log_artifact(run_id, str(path))
        log.info(f"  Logged artifact: {path.name}")
    except Exception as exc:
        log.warning(f"  Could not log {path.name}: {exc}")
