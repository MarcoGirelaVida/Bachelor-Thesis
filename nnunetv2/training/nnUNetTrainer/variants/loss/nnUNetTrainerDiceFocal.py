"""
nnUNetTrainerDiceFocal — compatibility stub for inference.

This trainer was originally trained on the old codebase (Dataset002,
nnUNetPlans, 3d_fullres, fold 0). The class definition is only needed so
that nnUNetv2_predict can resolve the trainer name from the checkpoint.
All architecture and preprocessing parameters are embedded in the
checkpoint itself, so no training-specific overrides are needed here.
"""
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerDiceFocal(nnUNetTrainer):
    """Inference-only stub — weights and plans are loaded from checkpoint."""
    pass
