"""
Tensor utility functions for segmentation tasks.
Handles conversion between label maps and one-hot encodings for both 2D and 3D data.
"""
import torch


def convert_to_one_hot(y_pred: torch.Tensor, y_true: torch.Tensor):
    """
    Convert prediction and ground-truth to one-hot encoding.

    Works for:
    - 2D data: y_pred (B, C, H, W),  y_true (B, H, W)
    - 3D data: y_pred (B, C, D, H, W), y_true (B, D, H, W)

    If both tensors are already one-hot encoded, returns them as-is.

    Parameters
    ----------
    y_pred : torch.Tensor
        Raw logits or one-hot predictions.
    y_true : torch.Tensor
        Integer label map or one-hot ground truth.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        One-hot encoded (y_pred, y_true).
    """
    def is_one_hot(tensor: torch.Tensor) -> bool:
        return (tensor.sum(dim=1) == 1).all() and torch.all((tensor == 0) | (tensor == 1))

    if is_one_hot(y_pred) and is_one_hot(y_true):
        return y_pred, y_true

    if y_pred.dim() == 4 and y_true.dim() == 3:  # 2D: (B,C,H,W) / (B,H,W)
        B, C, H, W = y_pred.shape
        y_pred_classes = torch.argmax(y_pred, dim=1, keepdim=True)
        y_pred_oh = torch.zeros(B, C, H, W, device=y_pred.device)
        y_pred_oh.scatter_(1, y_pred_classes, 1)
        y_true_oh = torch.zeros(B, C, H, W, device=y_true.device)
        y_true_oh.scatter_(1, y_true.unsqueeze(1).long(), 1)
        return y_pred_oh, y_true_oh

    elif y_pred.dim() == 5 and y_true.dim() == 4:  # 3D: (B,C,D,H,W) / (B,D,H,W)
        B, C, D, H, W = y_pred.shape
        y_pred_classes = torch.argmax(y_pred, dim=1, keepdim=True)
        y_pred_oh = torch.zeros(B, C, D, H, W, device=y_pred.device)
        y_pred_oh.scatter_(1, y_pred_classes, 1)
        y_true_oh = torch.zeros(B, C, D, H, W, device=y_true.device)
        y_true_oh.scatter_(1, y_true.unsqueeze(1).long(), 1)
        return y_pred_oh, y_true_oh

    else:
        raise ValueError(
            f"Unsupported tensor dimensions: y_pred={y_pred.dim()}D, y_true={y_true.dim()}D. "
            "Expected 2D (4D pred / 3D true) or 3D (5D pred / 4D true)."
        )


def to_one_hot(tensor: torch.Tensor, n_classes: int) -> torch.Tensor:
    """
    Convert an integer label map to one-hot encoding.

    Parameters
    ----------
    tensor : torch.Tensor
        Label map. Shape (B, H, W) for 2D or (B, D, H, W) for 3D.
    n_classes : int
        Number of classes.

    Returns
    -------
    torch.Tensor
        One-hot tensor. Shape (B, C, H, W) or (B, C, D, H, W).
    """
    if tensor.dim() == 3:  # 2D
        B, H, W = tensor.shape
        one_hot = torch.zeros(B, n_classes, H, W, device=tensor.device)
        one_hot.scatter_(1, tensor.unsqueeze(1).long(), 1)
    elif tensor.dim() == 4:  # 3D
        B, D, H, W = tensor.shape
        one_hot = torch.zeros(B, n_classes, D, H, W, device=tensor.device)
        one_hot.scatter_(1, tensor.unsqueeze(1).long(), 1)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {tensor.dim()}D.")
    return one_hot
