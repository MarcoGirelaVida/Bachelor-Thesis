"""Loss-function variants layered on the winning fine-tune recipe.

All trainers here inherit `nnUNetTrainer1e3_250e_DA5_polylrlin` (ISO + DA5 augmentation
+ PolyLR-with-linear-warmup, 250 epochs, lr=1e-3, fine-tuned from the Dataset999
pretrain). They change ONE thing — the loss (`_build_loss`) — so any difference in test
metrics is attributable to the loss, holding the winning configuration fixed. The
baseline for the comparison is the parent trainer itself (Dice+CE, test tumor dice 0.623).
"""
import numpy as np
import torch

from nnunetv2.training.loss.compound_losses import DC_and_topk_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.focal_tversky import FocalTverskyLoss
from nnunetv2.training.nnUNetTrainer.variants.lr_schedule.nnUNetTrainer_finetuning import (
    nnUNetTrainer1e3_250e_DA5_polylrlin,
)
from nnunetv2.utilities.helpers import softmax_helper_dim1


def _wrap_deep_supervision(trainer, loss):
    """Standard nnU-Net deep-supervision wrapper: exponentially-decaying weights,
    lowest resolution dropped. Identical to the base trainer's _build_loss tail."""
    if trainer.enable_deep_supervision:
        deep_supervision_scales = trainer._get_deep_supervision_scales()
        weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
        weights[-1] = 0
        weights = weights / weights.sum()
        loss = DeepSupervisionWrapper(loss, weights)
    return loss


class nnUNetTrainer1e3_250e_DA5_polylrlin_DiceTopK10(nnUNetTrainer1e3_250e_DA5_polylrlin):
    """Winning recipe with the CE term swapped for TopK-10 hard-voxel mining
    (Dice + TopK10). Only backprops the hardest 10% of voxels for the CE part."""

    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        loss = DC_and_topk_loss(
            {"batch_dice": self.configuration_manager.batch_dice, "smooth": 1e-5,
             "do_bg": False, "ddp": self.is_ddp},
            {"k": 10, "label_smoothing": 0.0},
            weight_ce=1,
            weight_dice=1,
            ignore_label=self.label_manager.ignore_label,
        )
        return _wrap_deep_supervision(self, loss)


class nnUNetTrainer1e3_250e_DA5_polylrlin_FocalTversky(nnUNetTrainer1e3_250e_DA5_polylrlin):
    """Winning recipe with a Focal-Tversky loss, tunable to PDAC tumor's failure mode
    (asymmetric FP/FN weighting + focal hard-case focus). See focal_tversky.py.
    alpha/beta/gamma below are the knobs to tune on trainval."""

    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        loss = FocalTverskyLoss(
            apply_nonlin=softmax_helper_dim1,
            batch_dice=self.configuration_manager.batch_dice,
            do_bg=False,
            smooth=1e-5,
            ddp=self.is_ddp,
            # Aimed at ds004 tumor's failure mode (per per-case diagnosis): the
            # dominant dice/HD95 killers are FALSE-POSITIVE islands on small tumors,
            # so lean alpha>beta to punish FP — but only mildly, since a few large
            # tumors are under-segmented and a hard FP penalty would worsen those.
            alpha=0.6,     # FP weight (>0.5 curbs spurious islands)
            beta=0.4,      # FN weight
            gamma=1.333,   # focal exponent (4/3, canonical) — focus on hard, low-overlap cases
        )
        return _wrap_deep_supervision(self, loss)
