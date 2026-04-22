"""
tracking/
=========
Experiment observation infrastructure for nnUNet training runs.

This package handles everything *outside* the training loop:
  - Parsing nnUNet output files into clean Python objects   (nnunet.py)
  - Background MLflow metric logging                        (poller.py)
  - Post-training artifact collection                       (artifacts.py)
  - Telegram training notifications                         (notifier.py)
  - Immutable run configuration                             (config.py)

Nothing in this package modifies nnUNet in any way.
"""

from tracking.config import RunConfig
from tracking.nnunet import EpochMetrics, read_training_log

__all__ = ["RunConfig", "EpochMetrics", "read_training_log"]
