"""
Tensor utility functions for segmentation tasks.
"""
import torch
import torch.nn.functional as F


def to_one_hot(tensor: torch.Tensor, n_classes: int) -> torch.Tensor:
    """
    Convert an integer label map to one-hot encoding.

    Works for any spatial dimensionality:
      - 2D: (B, H, W)    → (B, C, H, W)
      - 3D: (B, D, H, W) → (B, C, D, H, W)

    Parameters
    ----------
    tensor : torch.Tensor
        Integer label map.
    n_classes : int
        Number of classes.

    Returns
    -------
    torch.Tensor
        Float one-hot tensor with the class axis at dim=1.
    """
    return F.one_hot(tensor.long(), n_classes).movedim(-1, 1).float()
