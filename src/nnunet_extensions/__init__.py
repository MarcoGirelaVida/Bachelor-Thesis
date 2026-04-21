"""
src/nnunet_extensions/__init__.py
==================================
Custom nnUNetv2 trainer extensions for pancreatic segmentation.

Trainers defined here are discoverable by nnUNetv2 via the -tr CLI flag,
provided this package is on PYTHONPATH (which it is when running inside the
pixi nnunet environment after `pip install -e .` or via PYTHONPATH export).

Available trainers
------------------
nnUNetTrainerTumorOversample
    Restricts the foreground oversampling quota to class 2 (tumor) only.
    All other foreground classes are treated as background for sampling,
    maximising the fraction of training patches that contain tumor voxels.

nnUNetTrainerDiceFocal
    Extends nnUNetTrainerTumorOversample by replacing the default Dice+CE
    loss with Dice + Focal loss (γ=2, α=0.5).  This down-weights easy
    background / abundant-class voxels and concentrates gradient signal on
    hard-to-classify tumor boundaries.
"""

from src.nnunet_extensions.nnunet_trainer_tumor_oversample import (
    nnUNetTrainerTumorOversample,
)
from src.nnunet_extensions.nnunet_trainer_dice_focal import (
    nnUNetTrainerDiceFocal,
)

__all__ = [
    "nnUNetTrainerTumorOversample",
    "nnUNetTrainerDiceFocal",
]
