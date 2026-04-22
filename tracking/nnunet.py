"""
tracking/nnunet.py
==================
Reads nnUNet's structured output files into clean Python objects.

Data source
-----------
nnUNet writes its per-epoch metrics into every ``.pth`` checkpoint file under
the ``'logging'`` key, which contains the ``LocalLogger.my_fantastic_logging``
dict with these lists (one value per epoch):

  - ``train_losses``             float
  - ``val_losses``               float
  - ``mean_fg_dice``             float, mean foreground Dice
  - ``ema_fg_dice``              float, EMA-smoothed foreground Dice
  - ``dice_per_class_or_region`` list[float], per-class Dice (classes 1..N)
  - ``lrs``                      float, learning rate

We read ``checkpoint_latest.pth`` (written every epoch) rather than
``debug.json`` (whose values are all stringified via ``str()`` and therefore
not machine-readable).

The torch.load call uses ``map_location='cpu'`` and ``weights_only=False``
so we can read the metrics without a GPU and without needing to reconstruct
the model weights.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

from tracking.config import CLASS_NAMES

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpochMetrics:
    """
    All metrics for a single completed epoch.

    Attributes
    ----------
    epoch : int
        Zero-based epoch index.
    train_loss : float
    val_loss : float
    mean_fg_dice : float
        Mean foreground Dice across all non-background classes.
    ema_fg_dice : float
        Exponential moving average of ``mean_fg_dice`` (nnUNet's best-model criterion).
    dice_per_class : dict[str, float]
        Per-class Dice keyed by class name
        (e.g. ``{"pancreas": 0.85, "tumor": 0.42}``).
    lr : float
        Learning rate at this epoch.
    """

    epoch: int
    train_loss: float
    val_loss: float
    mean_fg_dice: float
    ema_fg_dice: float
    dice_per_class: dict[str, float] = field(default_factory=dict)
    lr: float = float("nan")

    def as_mlflow_metrics(self) -> dict[str, float]:
        """Flat dict ready for ``mlflow.log_metrics(step=self.epoch)``."""
        return {
            "train_loss":   self.train_loss,
            "val_loss":     self.val_loss,
            "mean_fg_dice": self.mean_fg_dice,
            "ema_fg_dice":  self.ema_fg_dice,
            "lr":           self.lr,
            **{f"val_dice_{cls}": v for cls, v in self.dice_per_class.items()},
        }


def read_training_log(output_folder: Path) -> list[EpochMetrics]:
    """
    Parse nnUNet's ``checkpoint_latest.pth`` and return one ``EpochMetrics``
    per completed epoch.

    Returns an empty list if the checkpoint does not yet exist or is being
    written concurrently — safe to call from a polling thread.

    Parameters
    ----------
    output_folder : Path
        The nnUNet checkpoint folder
        (e.g. ``nnUNet_results/Dataset002/.../fold_0``).
    """
    checkpoint_path = output_folder / "checkpoint_latest.pth"
    if not checkpoint_path.exists():
        return []

    try:
        import torch
        ckpt = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except Exception as exc:
        # Checkpoint is being written — skip this poll cycle.
        log.debug(f"Could not load checkpoint (likely mid-write): {exc}")
        return []

    logger_data: dict = ckpt.get("logging", {})
    if not isinstance(logger_data, dict):
        return []

    train_losses = logger_data.get("train_losses", [])
    val_losses   = logger_data.get("val_losses", [])
    mean_fg      = logger_data.get("mean_fg_dice", [])
    ema_fg       = logger_data.get("ema_fg_dice", [])
    dice_raw     = logger_data.get("dice_per_class_or_region", [])
    lrs          = logger_data.get("lrs", [])

    n = min(len(train_losses), len(val_losses))  # epochs fully written

    metrics = []
    for i in range(n):
        # dice_per_class_or_region is a list-of-lists: [epoch][class_position]
        # class positions are 0-indexed: class 1 → index 0, class 2 → index 1, etc.
        dice_list: list[float] = dice_raw[i] if i < len(dice_raw) else []
        dice_per_class = {
            cls_name: float(dice_list[cls_idx - 1])
            for cls_idx, cls_name in CLASS_NAMES.items()
            if (cls_idx - 1) < len(dice_list)
        }
        metrics.append(EpochMetrics(
            epoch          = i,
            train_loss     = float(train_losses[i]),
            val_loss       = float(val_losses[i]),
            mean_fg_dice   = float(mean_fg[i])  if i < len(mean_fg)  else math.nan,
            ema_fg_dice    = float(ema_fg[i])   if i < len(ema_fg)   else math.nan,
            dice_per_class = dice_per_class,
            lr             = float(lrs[i])       if i < len(lrs)      else math.nan,
        ))
    return metrics
