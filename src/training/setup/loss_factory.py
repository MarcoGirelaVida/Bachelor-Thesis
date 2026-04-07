import torch.nn as nn
from src.losses.dice import DiceFocalLoss, DiceCELoss, MulticlassDiceLoss
from src.losses.focal import FocalLoss
from src.losses.combined_loss import CombinedLoss

_LOSS_FUNCTIONS = {
    "DiceFocalLoss": DiceFocalLoss,
    "DiceCELoss": DiceCELoss,
    "MulticlassDiceLoss": MulticlassDiceLoss,
    "FocalLoss": FocalLoss,
    "CombinedLoss": CombinedLoss,
    "CrossEntropyLoss": nn.CrossEntropyLoss
}

def get_loss_fn(config):
    """
    Get the loss function according to the configuration.
    It expects config["training"]["loss_function"] and config["training"]["loss_params"].

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    
    Returns
    -------
    torch.nn.Module
        Loss function instance.
    """
    loss_name = config.get("loss_function", "DiceFocalLoss")

    if loss_name not in _LOSS_FUNCTIONS:
        raise ValueError(
            f"Unknown loss function: {loss_name}. Available: {list(_LOSS_FUNCTIONS.keys())}"
        )

    # Initialize loss function with its respective parameters
    loss_params = config.get("loss_params", {})
    return _LOSS_FUNCTIONS[loss_name](**loss_params)
