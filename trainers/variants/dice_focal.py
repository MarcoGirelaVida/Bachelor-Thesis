"""
trainers/variants/dice_focal.py
================================
Custom trainer combining tumor-class oversampling with Dice + Focal loss.

Loss design
-----------
    L_total = w_dice · L_Dice  +  w_focal · L_Focal

With default weights (1.0 + 1.0) this is equivalent to the original Dice+CE
budget but with Focal replacing CE. γ=2 is the standard value from Lin et al.

Usage (via nnUNetv2 CLI)
-------------------------
    nnUNetv2_train <dataset_id> 3d_lowres 0 -tr nnUNetTrainerDiceFocal --npz
    nnUNetv2_train <dataset_id> 3d_cascade_fullres 0 -tr nnUNetTrainerDiceFocal
"""

from __future__ import annotations

import numpy as np

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

from trainers.losses.focal import DC_and_focal_loss
from trainers.variants.tumor_oversample import nnUNetTrainerTumorOversample

# ── Focal loss hyperparameters ────────────────────────────────────────────────
FOCAL_GAMMA: float = 2.0   # Standard value (Lin et al., 2017)
FOCAL_ALPHA: float = 0.5   # Uniform class weighting; Dice already handles class imbalance
WEIGHT_DICE:  float = 1.0
WEIGHT_FOCAL: float = 1.0


class nnUNetTrainerDiceFocal(nnUNetTrainerTumorOversample):
    """
    nnUNetTrainer with:
      - Tumor-only foreground oversampling (inherited from parent)
      - Dice + Focal loss (this class)

    Parameters that differ from the default nnUNetTrainer
    -------------------------------------------------------
    Loss: DC_and_focal_loss(gamma=2.0, alpha=0.5) instead of DC_and_CE_loss
    All other hyperparameters (LR schedule, batch size, patch size, augmentation)
    are determined automatically by nnUNet's planning as usual.
    """

    def _build_loss(self):
        """
        Replace the default Dice + CE with Dice + Focal.

        The deep-supervision wrapping (exponentially decaying weights for each
        resolution level) is identical to the base trainer.
        """
        if self.label_manager.has_regions:
            raise NotImplementedError(
                "nnUNetTrainerDiceFocal does not support region-based label managers. "
                "Use conventional integer label maps."
            )

        loss = DC_and_focal_loss(
            soft_dice_kwargs={
                "batch_dice": self.configuration_manager.batch_dice,
                "smooth":     1e-5,
                "do_bg":      False,
                "ddp":        self.is_ddp,
            },
            focal_kwargs={
                "gamma": FOCAL_GAMMA,
                "alpha": FOCAL_ALPHA,
            },
            weight_dice=WEIGHT_DICE,
            weight_focal=WEIGHT_FOCAL,
            ignore_label=self.label_manager.ignore_label,
        )

        # Wrap with deep supervision (same as parent _build_loss)
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)

        self.print_to_log_file(
            f"[DiceFocal] Using DC_and_focal_loss: "
            f"gamma={FOCAL_GAMMA}, alpha={FOCAL_ALPHA}, "
            f"w_dice={WEIGHT_DICE}, w_focal={WEIGHT_FOCAL}"
        )
        return loss
