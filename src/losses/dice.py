"""
Loss functions for pancreatic multi-label segmentation.

Thin subclasses of MONAI losses that set sensible defaults for
multi-class segmentation from raw logits and integer label maps
(softmax=True, to_onehot_y=True). All defaults are overridable
via YAML ``loss_params``.

Available:
    - DiceFocalLoss      (recommended — best for class-imbalanced tasks)
    - DiceCELoss         (alternative — more stable in early training)
    - MulticlassDiceLoss (lightweight pure-PyTorch fallback)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.losses import DiceFocalLoss as _DiceFocalLoss
from monai.losses import DiceCELoss as _DiceCELoss


class DiceFocalLoss(_DiceFocalLoss):
    """
    Dice + Focal loss for multi-class segmentation.

    Defaults (all overridable via kwargs):
      - softmax=True          : applies softmax to raw logits
      - to_onehot_y=True      : converts integer labels to one-hot internally
      - include_background=False : skips background class (index 0) in loss
      - gamma=2.0             : focal focusing parameter

    The focal term up-weights hard misclassified voxels, critical
    for the tumor class (small and class-imbalanced).
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("softmax", True)
        kwargs.setdefault("to_onehot_y", True)
        kwargs.setdefault("include_background", False)
        kwargs.setdefault("gamma", 2.0)
        super().__init__(**kwargs)


class DiceCELoss(_DiceCELoss):
    """
    Dice + Cross-Entropy loss for multi-class segmentation.

    Defaults:
      - softmax=True, to_onehot_y=True
      - include_background=True (CE benefits from background gradients)

    More training-stable than DiceFocalLoss in early epochs.
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("softmax", True)
        kwargs.setdefault("to_onehot_y", True)
        super().__init__(**kwargs)


class MulticlassDiceLoss(nn.Module):
    """
    Simple multi-class Dice loss (pure PyTorch).
    Kept as a lightweight fallback; prefer DiceFocalLoss for real training.
    """

    def __init__(self, smooth: float = 1e-6, ignore_background: bool = True, class_weights=None):
        super().__init__()
        self.smooth = smooth
        self.ignore_background = ignore_background
        self.class_weights = class_weights

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        num_classes = y_pred.shape[1]
        y_true_oh = F.one_hot(y_true.long(), num_classes).movedim(-1, 1).float()
        y_pred_soft = F.softmax(y_pred.float(), dim=1)
        start = 1 if self.ignore_background else 0
        dice_loss = 0.0
        total_weight = 0.0

        for c in range(start, num_classes):
            pred_c = y_pred_soft[:, c, ...]
            true_c = y_true_oh[:, c, ...]
            intersection = torch.sum(pred_c * true_c)
            union = torch.sum(pred_c) + torch.sum(true_c)
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            weight = self.class_weights[c - start] if self.class_weights is not None else 1.0
            dice_loss += (1.0 - dice.mean()) * weight
            total_weight += weight

        denom = total_weight if total_weight > 0 else (num_classes - start)
        return dice_loss / denom
