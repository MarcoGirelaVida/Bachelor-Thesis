"""
Custom nnUNetTrainer variants.

Every class exported here is a drop-in replacement for nnUNetTrainer
and can be selected via nnUNetv2_train's ``-tr`` flag after running
``python scripts/register_trainers.py``.
"""

from trainers.variants.tumor_oversample import (
    TumorOversampledDataLoader,
    nnUNetTrainerTumorOversample,
)
from trainers.variants.dice_focal import nnUNetTrainerDiceFocal

__all__ = [
    "TumorOversampledDataLoader",
    "nnUNetTrainerTumorOversample",
    "nnUNetTrainerDiceFocal",
]
