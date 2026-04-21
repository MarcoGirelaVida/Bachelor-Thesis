"""
Focal loss for multi-class segmentation.
"""
from monai.losses import FocalLoss as _FocalLoss


class FocalLoss(_FocalLoss):
    """
    Focal loss for multi-class segmentation.

    Defaults (all overridable via kwargs):
      - use_softmax=True      : applies softmax to raw logits
      - to_onehot_y=True      : converts integer labels to one-hot internally
      - include_background=False

    Note: MONAI's FocalLoss uses ``use_softmax`` (not ``softmax``).
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("use_softmax", True)
        kwargs.setdefault("to_onehot_y", True)
        kwargs.setdefault("include_background", False)
        super().__init__(**kwargs)
