"""
src/nnunet_extensions/focal_loss.py
=====================================
Focal loss + Dice compound loss compatible with nnUNetv2's training pipeline.

Why Focal instead of Cross-Entropy?
------------------------------------
Focal loss (Lin et al., 2017) addresses extreme class imbalance by adding a
modulating factor (1 - p_t)^γ to the standard CE term:

    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

* When a voxel is misclassified (p_t → 0), (1-p_t)^γ ≈ 1  → full gradient.
* When it's easy to classify (p_t → 1), (1-p_t)^γ ≈ 0   → suppressed gradient.

For pancreatic tumors (<1% of voxels), the background is overwhelmingly "easy"
for the network. CE gives equal weight to all easy background voxels; Focal
loss down-weights them automatically, concentrating learning signal on the
small, ambiguous tumor region.

γ = 2  (standard from original paper; sufficient for our imbalance ratio)
α = 0.5 (balanced; no per-class reweighting on top — let Dice handle that)

Implementation notes
---------------------
* We apply softmax internally (raw logits in, probability per class out).
* The per-voxel focal weights are computed from softmax probabilities, then
  multiplied into the log-softmax CE term (numerically stable).
* Deep supervision is handled by the caller (DeepSupervisionWrapper).
* An ignore_label (mapped from nnUNet's -1 padding) is supported.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-class focal loss for dense prediction (semantic segmentation).

    Parameters
    ----------
    gamma : float
        Focusing parameter.  γ=0 recovers standard CE; γ=2 is the standard
        recommended value from Lin et al.
    alpha : float | None
        Scalar weight applied to the foreground term (inverse-frequency style).
        Set to None to disable class weighting entirely.
    ignore_index : int | None
        Voxels with this label are excluded from the loss computation.
        nnUNetv2 uses -1 internally; pass that value here.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = None,
        ignore_index: int | None = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        net_output : (B, C, *spatial)
            Raw logits from the network.
        target : (B, 1, *spatial)
            Integer class labels (same convention as nnUNetv2's CE branch).

        Returns
        -------
        Scalar tensor — mean focal loss over non-ignored voxels.
        """
        # target arrives as (B, 1, *spatial) — squeeze the channel dim
        target_flat = target[:, 0].long()  # (B, *spatial)

        # Build ignore mask before any modification
        if self.ignore_index is not None:
            valid_mask = target_flat != self.ignore_index          # (B, *spatial)
            # Replace ignored voxels with 0 so softmax does not crash
            target_flat = target_flat.clone()
            target_flat[~valid_mask] = 0
        else:
            valid_mask = torch.ones_like(target_flat, dtype=torch.bool)

        # Softmax probabilities — (B, C, *spatial)
        probs = F.softmax(net_output, dim=1)

        # Log-softmax for numerically stable CE
        log_probs = F.log_softmax(net_output, dim=1)   # (B, C, *spatial)

        # Gather the probability of the true class at each voxel
        # target_flat: (B, *spatial) → need (B, 1, *spatial) for gather
        target_for_gather = target_flat.unsqueeze(1)   # (B, 1, *spatial)
        p_t = probs.gather(1, target_for_gather).squeeze(1)          # (B, *spatial)
        log_p_t = log_probs.gather(1, target_for_gather).squeeze(1)  # (B, *spatial)

        # Focal weight: (1 - p_t)^γ
        focal_weight = (1.0 - p_t).pow(self.gamma)  # (B, *spatial)

        # Per-voxel focal loss: -α · (1 - p_t)^γ · log(p_t)
        if self.alpha is not None:
            loss = -self.alpha * focal_weight * log_p_t
        else:
            loss = -focal_weight * log_p_t

        # Apply ignore mask and average
        loss = loss * valid_mask.float()
        n_valid = valid_mask.float().sum().clamp(min=1.0)
        return loss.sum() / n_valid


class DC_and_focal_loss(nn.Module):
    """
    Compound Dice + Focal loss, drop-in replacement for nnUNetv2's DC_and_CE_loss.

    Parameters
    ----------
    soft_dice_kwargs : dict
        Keyword arguments forwarded to MemoryEfficientSoftDiceLoss.
        Must include 'batch_dice', 'smooth', 'do_bg', 'ddp'.
    focal_kwargs : dict
        Keyword arguments forwarded to FocalLoss (gamma, alpha).
    weight_dice : float
        Weight for the Dice term.
    weight_focal : float
        Weight for the Focal term.
    ignore_label : int | None
        Passed to both sub-losses (nnUNet's padding label, usually -1).
    """

    def __init__(
        self,
        soft_dice_kwargs: dict,
        focal_kwargs: dict,
        weight_dice: float = 1.0,
        weight_focal: float = 1.0,
        ignore_label: int | None = None,
    ) -> None:
        super().__init__()
        from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
        from nnunetv2.utilities.helpers import softmax_helper_dim1

        self.weight_dice = weight_dice
        self.weight_focal = weight_focal
        self.ignore_label = ignore_label

        self.dc = MemoryEfficientSoftDiceLoss(
            apply_nonlin=softmax_helper_dim1, **soft_dice_kwargs
        )
        self.focal = FocalLoss(
            ignore_index=ignore_label,
            **focal_kwargs,
        )

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        net_output : (B, C, *spatial)
        target : (B, 1, *spatial)  — integer class labels
        """
        if self.ignore_label is not None:
            assert target.shape[1] == 1, (
                "ignore_label is not implemented for one-hot encoded targets "
                "in DC_and_focal_loss"
            )
            mask = target != self.ignore_label          # (B, 1, *spatial)
            target_dice = torch.where(mask, target, torch.zeros_like(target))
        else:
            target_dice = target
            mask = None

        dc_loss    = self.dc(net_output, target_dice, loss_mask=mask) if self.weight_dice != 0 else 0
        focal_loss = self.focal(net_output, target)                   if self.weight_focal != 0 else 0

        return self.weight_dice * dc_loss + self.weight_focal * focal_loss
