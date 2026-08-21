"""Foreground-sampling variants layered on the winning fine-tune recipe.

All trainers here inherit `nnUNetTrainer1e3_250e_DA5_polylrlin` (ISO + DA5, PolyLR
with linear warmup, 250 epochs, lr=1e-3, fine-tuned from the Dataset999 pretrain).
They change ONE thing — how a *forced-foreground* patch chooses which class to center
on — so any difference in test metrics is attributable to the sampling, holding the
winning configuration fixed. Baseline = the parent trainer (uniform draw).

Why this lever exists
---------------------
nnU-Net guarantees a fraction of each batch is centered on foreground
(`oversample_foreground_percent=0.33`; with batch_size 2 that is exactly 1 of 2
patches, i.e. 50%). But *which* foreground class anchors that patch is drawn
UNIFORMLY over the classes present in the case (data_loader.py:_select_foreground_class).
With 4 labels (1=pancreas, 2=tumor, 3=veins, 4=arteries) tumor gets only ~1/4 of the
forced-fg patches — the same budget as the auxiliary vessels, which exist only to help
tumor. Net: only ~12.5% of all training patches are guaranteed tumor-centered, and
*less* on cases where the tumor is small/absent. The extra labels were added to improve
tumor segmentation, not for their own sake, so spending equal sampling budget on them
is wasteful.

These variants re-weight the draw toward tumor via `self.fg_sampling_weights = {2: W}`.
Labels not listed keep weight 1.0. With all four classes present, tumor's share of the
forced-fg patches becomes W/(W+3):

    W=3  -> 50.0%  (2x the uniform 25%; ~25% of ALL patches tumor-centered)
    W=5  -> 62.5%  (2.5x;               ~31% of ALL patches)

Only classes actually present in a case can be drawn, so weighting never invents tumor
where there is none — it just spends more of the *available* fg budget on it. The bias
is applied to the TRAIN loader only; the validation pseudo-dice sampling stays uniform
so its curve remains comparable to every other trainer.
"""
import torch

from nnunetv2.training.nnUNetTrainer.variants.lr_schedule.nnUNetTrainer_finetuning import (
    nnUNetTrainer1e3_250e,
    nnUNetTrainer1e3_250e_DA5_polylrlin,
)

TUMOR_LABEL = 2


class nnUNetTrainer1e3_250e_DA5_polylrlin_tumorFgW3(nnUNetTrainer1e3_250e_DA5_polylrlin):
    """Moderate: tumor 3x as likely as each other class to anchor a forced-fg patch
    (tumor = 50% of forced-fg draws when all four classes are present)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.fg_sampling_weights = {TUMOR_LABEL: 3.0}


class nnUNetTrainer1e3_250e_DA5_polylrlin_tumorFgW5(nnUNetTrainer1e3_250e_DA5_polylrlin):
    """Aggressive: tumor 5x as likely as each other class to anchor a forced-fg patch
    (tumor = 62.5% of forced-fg draws when all four classes are present)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.fg_sampling_weights = {TUMOR_LABEL: 5.0}


# ── Variants on the TRUE cross-validated winner (plain aug / Median, no DA5) ──────
# After 4-fold CV overturned the fold-0 ranking, the real winner is nnUNetTrainer1e3_250e
# (plain default augmentation, default PolyLR) on ResEncLMedian. These re-base the
# tumor-weighted sampling onto that recipe so the ablation sits on the right foundation.

class nnUNetTrainer1e3_250e_tumorFgW3(nnUNetTrainer1e3_250e):
    """Winner (plain/Median) with tumor 3x as likely to anchor a forced-fg patch
    (tumor = 50% of forced-fg draws when all four classes are present)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.fg_sampling_weights = {TUMOR_LABEL: 3.0}


class nnUNetTrainer1e3_250e_tumorFgW5(nnUNetTrainer1e3_250e):
    """Winner (plain/Median) with tumor 5x as likely to anchor a forced-fg patch
    (tumor = 62.5% of forced-fg draws when all four classes are present)."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.fg_sampling_weights = {TUMOR_LABEL: 5.0}
