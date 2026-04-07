"""
Loss functions for pancreatic multi-label segmentation.

All losses wrap MONAI implementations — no custom PyTorch losses.
Available:
    - DiceFocalLoss   (recommended: best empirical results)
    - DiceCELoss      (alternative: more stable for early training)
    - MulticlassDiceLoss (simple custom fallback)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.losses import DiceLoss as MONAIDiceLoss
from monai.losses import DiceFocalLoss as MONAIDiceFocalLoss
from monai.losses import DiceCELoss as MONAIDiceCELoss


# ---------------------------------------------------------------------------
# MulticlassDiceLoss  (pure PyTorch, kept as lightweight fallback)
# ---------------------------------------------------------------------------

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

        if y_true.dim() == 4:  # 3D: (B,D,H,W)
            y_true_oh = F.one_hot(y_true.long(), num_classes).permute(0, 4, 1, 2, 3).float()
        else:                   # 2D: (B,H,W)
            y_true_oh = F.one_hot(y_true.long(), num_classes).permute(0, 3, 1, 2).float()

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


# ---------------------------------------------------------------------------
# DiceFocalLoss  (MONAI wrapper — recommended)
# ---------------------------------------------------------------------------

class DiceFocalLoss(nn.Module):
    """
    Dice + Focal loss via MONAI.

    The focal term up-weights hard, misclassified voxels (gamma > 0),
    which is critical for the tumor class (small, class-imbalanced).

    Parameters
    ----------
    alpha : float or None
        Per-class weight for focal loss (None = uniform).
    gamma : float
        Focusing parameter. gamma=2.0 is the canonical default.
    include_background : bool
        Whether to include class-0 (background) in the loss.
    lambda_dice, lambda_focal : float
        Relative weights of each term.
    """

    def __init__(
        self,
        alpha=None,
        gamma: float = 2.0,
        reduction: str = "mean",
        include_background: bool = False,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
    ):
        super().__init__()
        self.loss_fn = MONAIDiceFocalLoss(
            alpha=alpha,
            gamma=gamma,
            reduction=reduction,
            include_background=include_background,
            lambda_dice=lambda_dice,
            lambda_focal=lambda_focal,
            softmax=True,  # y_pred is raw logits
        )

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        num_classes = y_pred.shape[1]
        if y_true.dim() == 3:   # 2D: (B,H,W) → one-hot (B,C,H,W)
            y_true = F.one_hot(y_true.long(), num_classes).permute(0, 3, 1, 2).float()
        elif y_true.dim() == 4:  # 3D: (B,D,H,W) → one-hot (B,C,D,H,W)
            y_true = F.one_hot(y_true.long(), num_classes).permute(0, 4, 1, 2, 3).float()
        return self.loss_fn(y_pred, y_true)


# ---------------------------------------------------------------------------
# DiceCELoss  (MONAI wrapper — more stable alternative)
# ---------------------------------------------------------------------------

class DiceCELoss(nn.Module):
    """
    Dice + Cross-Entropy loss via MONAI.

    More training-stable than DiceFocalLoss in early epochs
    (CE provides gradient even for empty predictions).

    Parameters
    ----------
    include_background : bool
    lambda_dice, lambda_ce : float
        Relative weights of each term.
    """

    def __init__(
        self,
        include_background: bool = True,
        reduction: str = "mean",
        lambda_dice: float = 1.0,
        lambda_ce: float = 1.0,
    ):
        super().__init__()
        self.loss_fn = MONAIDiceCELoss(
            include_background=include_background,
            reduction=reduction,
            lambda_dice=lambda_dice,
            lambda_ce=lambda_ce,
            softmax=True,
        )

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        num_classes = y_pred.shape[1]
        if y_true.dim() == 3:
            y_true = F.one_hot(y_true.long(), num_classes).permute(0, 3, 1, 2).float()
        elif y_true.dim() == 4:
            y_true = F.one_hot(y_true.long(), num_classes).permute(0, 4, 1, 2, 3).float()
        return self.loss_fn(y_pred, y_true)
